"""v0.7.4 phase-one completion pilot. Warm start from v073 grammar epoch 3.

Keep tokenizer and model architecture unchanged. Add positive synthetic
sentences, balanced foundation replay and prior grammar replay. Use small LR
and at most two epochs. No sealed-test reads or decoding rule changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from papiti_lm.corpus import Example, UNK
from papiti_lm import completion_curriculum as curriculum
from papiti_lm.grammar_curriculum import eligible_pairs
from scripts.train_papiti_foundation import (
    PROMPTS, atomic_state, digest, examples, key, load_split,
)
from scripts.train_papiti_robust import ROOT, corrupt_context
from scripts.train_papiti_grammar import evaluate, pair_scores
from scripts.eval_papiti_capacity import load_reference
from scripts.eval_papiti_robust import PREFIXES, SETTINGS, trace

REFERENCE = Path("artifacts/papiti_v073_grammar/grammar/epoch_03.pt")
OUT = Path("artifacts/papiti_v074_completion")
SEED, BATCH, LR, NOISE = 42, 24, .00005, .08
REPLAY_PER_LANG = 2250


def supported(tok, context, lang, text):
    return (UNK not in tok.encode(text)
            and len(tok.prompt(PROMPTS[lang])) + len(tok.encode(text)) <= context)


def prepare(args):
    rows, model, tok, meta = load_reference(args.data_dir, args.reference)
    if (meta.get("version") != "v0.7.3-grammar" or meta.get("arm") != "grammar"
            or meta.get("epoch") != 3 or model.config.d_model != 192):
        raise ValueError("expected v073 grammar epoch 3, not epoch 4 or replay")
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    valid = load_split(args.data_dir, manifest, "valid")
    known = {key(r["text"]) for r in rows}
    held = {key(r["text"]) for r in valid}
    if known & held:
        raise ValueError("foundation split overlap")
    old = eligible_pairs(tok, "train", known | held)
    old_keys = {key(s) for p in old for s in (p.good, p.bad)}
    old_dev = eligible_pairs(tok, "dev", known | held | old_keys)
    excluded = known | held | old_keys | {key(s) for p in old_dev for s in (p.good,p.bad)}
    # Reserve every new diagnostic string before constructing train rows.
    raw_dev = list(curriculum.diagnostics())
    dev = []
    seen_dev = set(excluded)
    dropped_dev = Counter()
    for p in raw_dev:
        keys = {key(p.good), key(p.bad)}
        if len(keys) != 2 or keys & seen_dev:
            dropped_dev["overlap"] += 1
            continue
        if not all(supported(tok, model.config.context, p.lang, s) for s in (p.good,p.bad)):
            dropped_dev["unknown_or_length"] += 1
            continue
        seen_dev.update(keys)
        dev.append(p)
    excluded.update(key(s) for p in raw_dev for s in (p.good,p.bad))
    fresh = []
    dropped = Counter()
    raw = list(curriculum.train())
    for lang, family, text in raw:
        identity = key(text)
        if identity in excluded:
            dropped["overlap"] += 1
            continue
        if not supported(tok, model.config.context, lang, text):
            dropped["unknown_or_length"] += 1
            continue
        excluded.add(identity)
        fresh.append((lang, family, text))
    if any(sum(r[0] == lang for r in fresh) < 100 for lang in PROMPTS):
        raise ValueError("insufficient encodable new curriculum; inspect tokenizer")
    if {p.lang for p in dev} != set(PROMPTS):
        raise ValueError("new diagnostic language coverage missing")
    rng = random.Random(SEED)
    replay = []
    for lang in PROMPTS:
        group = [r for r in rows if r["lang"] == lang]
        replay.extend(rng.sample(group, REPLAY_PER_LANG))
    records = examples(replay)
    records.extend(Example("grammar-" + p.family, PROMPTS[p.lang], p.good) for p in old)
    records.extend(Example("completion-" + family, PROMPTS[lang], text)
                   for lang, family, text in fresh)
    payload = {
        "new_train": [{"lang": l, "family": f, "text": t} for l,f,t in fresh],
        "replay_ids": [r["id"] for r in replay],
        "prior_grammar_train": [p.good for p in old],
        "old_dev": [[p.lang,p.family,p.good,p.bad] for p in old_dev],
        "new_dev": [[p.lang,p.family,p.good,p.bad] for p in dev],
    }
    sig = {
        "reference_sha256": digest(args.reference),
        "train": manifest["splits"]["train"]["sha256"],
        "valid": manifest["splits"]["valid"]["sha256"],
        "curriculum_sha256": hashlib.sha256(json.dumps(
            payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "script_sha256": digest(Path(__file__)),
        "seed": SEED, "batch": BATCH, "lr": LR, "noise_rate": NOISE,
        "width": model.config.d_model, "replay_per_lang": REPLAY_PER_LANG,
    }
    info = {
        "raw_new": len(raw), "eligible_new": len(fresh),
        "fresh_by_family": dict(Counter(l+"/"+f for l,f,_ in fresh)),
        "dropped_train": dict(dropped),
        "prior_grammar_replay": len(old), "foundation_replay": len(replay),
        "total_examples": len(records), "new_dev": dict(Counter(p.lang+"/"+p.family for p in dev)),
        "dropped_dev": dict(dropped_dev), "signature": sig,
        "test_untouched": True, "synthetic_new_data": True,
    }
    return model,tok,meta,valid,old_dev,dev,records,payload,sig,info


def metrics(model,tok,valid,old_dev,dev):
    result = evaluate(model,tok,valid,old_dev)
    result["completion_diagnostics"] = pair_scores(model,tok,dev)
    return result


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def train(args, prepared):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint
    model,tok,meta,valid,old_dev,dev,records,payload,sig,info = prepared
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    latest = out/"latest.pt"
    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    torch.manual_seed(SEED)
    start = 1
    if args.resume:
        state = torch.load(latest,map_location="cpu",weights_only=True)
        if state["signature"] != sig:
            raise ValueError("resume settings differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start = state["epoch"]+1
    elif latest.exists() or any(out.glob("epoch_*.pt")):
        raise ValueError("existing run; use --resume or a new output directory")
    write_json(out/"curriculum.json",dict(info, **payload))
    print(json.dumps({"version":"v0.7.4","start_epoch":start,**info},ensure_ascii=False),flush=True)
    if start == 1:
        baseline = metrics(model,tok,valid,old_dev,dev)
        write_json(out/"baseline.json",baseline)
        print(json.dumps({"model":"reference",**baseline},ensure_ascii=False),flush=True)
    seq = [tok.sequence(x,model.config.context) for x in records]
    for epoch in range(start,args.epochs+1):
        noise_rng = random.Random(74000+epoch)
        modified = [(corrupt_context(x,y,noise_rng,NOISE)[0],y) for x,y in seq]
        loader = DataLoader(modified,batch_size=BATCH,shuffle=True,collate_fn=_collate,
                            generator=torch.Generator().manual_seed(SEED+epoch))
        model.train()
        total,count = 0.,0
        for step,(x,y) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(x,y)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            n = int(y.ne(-100).sum())
            total += float(loss.detach())*n
            count += n
            if step % 100 == 0:
                print(json.dumps({"epoch":epoch,"step":step,"steps":len(loader),
                                  "train_nll":total/count}),flush=True)
        result = metrics(model,tok,valid,old_dev,dev)
        result.update(epoch=epoch,train_nll=total/count)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        save_checkpoint(out/("epoch_%02d.pt"%epoch),model,tok,
                        dict(meta,version="v0.7.4-completion",arm="completion",
                             epoch=epoch,signature=sig,
                             macro_char_nll=result["macro_char_nll"],
                             grammar_macro=result["grammar_macro"]))
        write_json(out/("metrics_%02d.json"%epoch),result)
        atomic_state(torch,latest,{"signature":sig,"epoch":epoch,
                     "model":model.state_dict(),"optimizer":optimizer.state_dict(),
                     "rng":torch.get_rng_state()})
    print("Training finished:",out,flush=True)


def compare(args, prepared):
    model,tok,meta,valid,old_dev,dev,records,payload,sig,info = prepared
    # Include all prior foundation rows, not just this run's replay subset.
    rows,_,_,_ = load_reference(args.data_dir,args.reference)
    known = {key(r["text"]) for r in rows}
    known.update(key(s) for s in payload["prior_grammar_train"])
    new_keys = {key(r["text"]) for r in payload["new_train"]}
    path = args.output_dir/("epoch_%02d.pt"%args.epoch)
    _,candidate,ctok,cmeta = load_reference(args.data_dir,path)
    if (cmeta.get("version") != "v0.7.4-completion"
            or cmeta.get("epoch") != args.epoch or cmeta.get("signature") != sig
            or (ctok.characters,ctok.merges) != (tok.characters,tok.merges)):
        raise ValueError("candidate checkpoint or tokenizer mismatch")
    results = []
    for name,m,t in (("reference",model,tok),("completion",candidate,ctok)):
        scores = metrics(m,t,valid,old_dev,dev)
        print(json.dumps({"model":name,**scores},ensure_ascii=False),flush=True)
        generations = []
        skipped = []
        for lang in PROMPTS:
            cases = [("legacy",p,temp,seed) for p in PREFIXES[lang] for temp,seed in SETTINGS]
            cases += [("new",p,temp,seed) for p in curriculum.NEW_PREFIXES[lang]
                      for temp,seed in ((0.,42),(.8,2026))]
            for group,prefix,temp,seed in cases:
                if UNK in t.encode(prefix):
                    skipped.append({"lang":lang,"prefix":prefix,"group":group})
                    continue
                row = trace(m,t,PROMPTS[lang],prefix,temp,seed)
                identity = key(row["output"])
                row.update(group=group,lang=lang,prefix=prefix,temperature=temp,seed=seed,
                           exact_prior_copy=identity in known,
                           exact_new_copy=identity in new_keys,
                           copied_training_sentence=identity in known or
                               (name=="completion" and identity in new_keys),
                           human_complete=None,human_lexical_ok=None,human_coherent=None,
                           human_fluent=None)
                generations.append(row)
                compact = {k:v for k,v in row.items() if k not in
                           ("generated_pieces","generated_token_ids")}
                print(json.dumps({"model":name,**compact},ensure_ascii=False),flush=True)
        summary = {}
        for group in ("legacy","new"):
            for lang in PROMPTS:
                batch = [r for r in generations if r["group"]==group and r["lang"]==lang]
                opportunities = sum(max(0,r["new_token_count"]-2) for r in batch)
                repeats = sum(r["repeated_trigrams"] for r in batch)
                summary[group+"/"+lang] = {
                    "n":len(batch),"eos":sum(r["eos"] for r in batch),
                    "repeated_cases":sum(r["repeated_trigrams"]>0 for r in batch),
                    "repeated_trigrams":repeats,"trigram_opportunities":opportunities,
                    "repeat_rate":repeats/opportunities if opportunities else None,
                    "exact_copies":sum(r["copied_training_sentence"] for r in batch),
                }
        print(json.dumps({"model":name,"summary":summary},ensure_ascii=False),flush=True)
        results.append({"model":name,"metrics":scores,"records":generations,
                        "skipped_prefixes":skipped,"summary":summary})
    report = args.output_dir/("compare_epoch_%02d.json"%args.epoch)
    write_json(report,{"results":results,"signature":sig,"test_untouched":True,
                       "human_review_required":True})
    print("Report saved:",report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","train","compare"])
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--epoch",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    a = p.parse_args()
    if not 1 <= a.epochs <= 2 or not 1 <= a.epoch <= 2:
        p.error("this pilot permits at most two epochs")
    prepared = prepare(a)
    if a.mode == "prepare":
        info = prepared[-1]
        write_json(a.output_dir/"prepared.json",dict(info,**prepared[-3]))
        print(json.dumps(info,ensure_ascii=False),flush=True)
    elif a.mode == "train":
        train(a,prepared)
    else:
        compare(a,prepared)


if __name__ == "__main__":
    main()
