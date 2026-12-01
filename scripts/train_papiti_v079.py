"""Compare matched noisy CE with dual-mode dynamic English loop unlikelihood.

Run train for each arm, then compare. Both start from v078 UL epoch 1.
Use equal per-mode mining budgets and balanced auxiliary draws when possible.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from papiti_lm.corpus import UNK
from papiti_lm.completion_curriculum import NEW_PREFIXES
from scripts.audit_papiti_v075 import rollout_audit
from scripts.eval_papiti_robust import PREFIXES, trace
from scripts.train_papiti_foundation import PROMPTS, atomic_state, digest, key
from scripts.train_papiti_robust import corrupt_context
from scripts.train_papiti_v075 import ROOT, REFERENCE, write_json
from scripts.train_papiti_v075_warm import BATCH, LR, NOISE, SEED, metrics
from scripts.train_papiti_v077 import (
    AUX_BATCH, INTERVAL, WEIGHT,
    bank_digest, loop_hits, prefix_of, prepare as prepare_v077, unlikelihood,
)

from scripts.train_papiti_v078 import OUT as V078_OUT, VERSION as V078_VERSION

OUT = Path("artifacts/papiti_v079_en_dual")
VERSION = "v0.7.9-en-dual"
START = V078_OUT / "unlikelihood" / "epoch_01.pt"
MODES = {"greedy": 0., "sampling": .8}


def prepare(a):
    from papiti_lm.model import load_checkpoint

    ref, tok, _, groups, dev, known, seq, selected, rows, v077 = prepare_v077(a)
    model, start_tok, meta = load_checkpoint(a.start_checkpoint)
    signature = meta.get("signature", {})
    if (meta.get("version"), meta.get("arm"), meta.get("epoch")) != (
        V078_VERSION, "unlikelihood", 1
    ) or signature.get("corpus") != v077["parent"] or signature.get("arm") != "unlikelihood":
        raise ValueError("expected v078 unlikelihood epoch 1 for this CE corpus")
    if (start_tok.characters, start_tok.merges) != (tok.characters, tok.merges) or model.config != ref.config:
        raise ValueError("checkpoint tokenizer or model configuration mismatch")

    common = {
        "version": VERSION,
        "corpus": v077["parent"],
        "start_sha256": digest(a.start_checkpoint),
        "script_sha256": digest(Path(__file__)),
        "seed": SEED,
        "batch": BATCH,
        "lr": LR,
        "noise_rate": NOISE,
        "optimizer": "AdamW",
        "weight_decay": .01,
        "steps_per_epoch": (len(seq) + BATCH - 1) // BATCH,
        "weight": WEIGHT,
        "interval": INTERVAL,
        "aux_batch": AUX_BATCH,
        "refresh_steps": a.refresh_steps,
        "mine_per_mode": a.mine_per_refresh,
        "mining_modes": MODES,
        "aux_mode_balance": "equal_when_available_no_duplicate_within_mode_batch",
    }
    return model, tok, meta, groups, dev, known, seq, selected, rows, common


def mining_inputs(tok, seq, selected, rows, dev):
    excluded = {key(s) for s in (*PREFIXES["en"], *NEW_PREFIXES["en"])}
    excluded.update(
        key(prefix_of(row["text"]))
        for split in ("valid", "old_valid")
        for row in rows[split] if row["lang"] == "en"
    )
    for pair in dev:
        if pair.lang == "en":
            excluded.update(key(prefix_of(s)) for s in (pair.good, pair.bad))
    candidates = []
    for row in sorted(selected, key=lambda row: str(row["id"])):
        if row["lang"] != "en":
            continue
        prefix = prefix_of(row["text"])
        normalized = key(prefix)
        if not normalized or normalized in excluded or UNK in tok.encode(prefix):
            continue
        excluded.add(normalized)
        candidates.append((str(row["id"]), prefix, tok.encode(row["text"])))

    natural = {
        block for _, answer in seq for _, block in loop_hits(answer)
    }
    return candidates, natural


def mine(model, tok, candidates, natural, budget, seed):
    # Both modes see the same randomly selected English training prefixes.
    candidates = list(candidates)
    random.Random(seed).shuffle(candidates)
    banks = {mode: [] for mode in MODES}
    prompt = tok.prompt(PROMPTS["en"])
    was_training = model.training
    try:
        for mode, temperature in MODES.items():
            seen = set()
            for i, (source_id, prefix, gold) in enumerate(candidates[:budget]):
                before = tok.encode(prefix)
                rollout_seed = SEED if mode == "greedy" else seed * 1009 + i + 1
                result = trace(model, tok, PROMPTS["en"], prefix, temperature, rollout_seed)
                response = before + result["generated_token_ids"]
                kept = 0
                for pos, block in loop_hits(response):
                    if pos < len(before) or block in natural or response[:pos + 1] == gold[:pos + 1]:
                        continue
                    context = (prompt + response[:pos])[-model.config.context:]
                    bad = response[pos]
                    identity = (tuple(context), bad)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    banks[mode].append({"lang": "en", "source_id": source_id,
                                        "context": context, "bad": bad})
                    kept += 1
                    if kept == 2:
                        break
    finally:
        model.train(was_training)
    return banks


def balanced_batch(banks, rng, size=AUX_BATCH):
    """Draw roughly equal mode quotas; fill shortages from the other bank.

    A target can appear in both banks, because mode attribution is separate.
    Each bank is sampled without replacement for this auxiliary update.
    """
    modes = list(MODES)
    quota = {m: size // len(modes) for m in modes}
    for m in rng.sample(modes, size % len(modes)):
        quota[m] += 1
    counts = {m: min(quota[m], len(banks[m])) for m in modes}
    remaining = size - sum(counts.values())
    order = modes[:]
    rng.shuffle(order)
    for m in order:
        extra = min(remaining, len(banks[m]) - counts[m])
        counts[m] += extra
        remaining -= extra
    batch = [r for m in modes for r in rng.sample(banks[m], counts[m])]
    rng.shuffle(batch)
    return batch, counts


def train(a,p):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint
    model,tok,meta,groups,dev,known,seq,selected,rows,sig=p
    sig = dict(sig, arm=a.arm)
    use_ul = a.arm == "unlikelihood"
    if use_ul:
        candidates, natural = mining_inputs(tok, seq, selected, rows, dev)
        if not candidates:
            raise ValueError("no eligible English training prefixes")
    out=a.output_dir/a.arm
    out.mkdir(parents=True,exist_ok=True)
    latest=out/"latest.pt"
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    torch.manual_seed(SEED)
    start=1
    if a.resume:
        state=torch.load(latest,map_location="cpu",weights_only=True)
        if state["signature"]!=sig:
            raise ValueError("resume signature mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start=state["epoch"]+1
    elif latest.exists() or any(out.glob("epoch_*.pt")):
        raise ValueError("existing run: use --resume or new output")
    print(json.dumps({"arm":a.arm,"train_count":len(seq),"signature":sig}),flush=True)
    for epoch in range(start,a.epochs+1):
        rng=random.Random(76100+epoch)
        noisy=[(corrupt_context(x,y,rng,NOISE)[0],y) for x,y in seq]
        loader=DataLoader(noisy,batch_size=BATCH,shuffle=True,collate_fn=_collate,
                          generator=torch.Generator().manual_seed(SEED+epoch))
        aux_rng=random.Random(77100+epoch)
        refreshes = []
        exposure = {mode: 0 for mode in MODES}
        model.train()
        total=count=aux_total=aux_count=0
        for step,(x,y) in enumerate(loader,1):
            if use_ul and (step - 1) % a.refresh_steps == 0:
                with torch.random.fork_rng(devices=[]):
                    banks = mine(model, tok, candidates, natural, a.mine_per_refresh,
                                 790000 + 1000 * epoch + step)
                tried = min(len(candidates), a.mine_per_refresh)
                refreshes.append({"step": step, "rollouts": tried * len(MODES),
                                  "targets": sum(len(b) for b in banks.values()),
                                  "modes": {m: {"rollouts": tried, "targets": len(b),
                                                "bank_sha256": bank_digest(b)}
                                            for m, b in banks.items()}})
                print(json.dumps({"epoch": epoch, "mining": refreshes[-1]}), flush=True)
            optimizer.zero_grad(set_to_none=True)
            ce=model.loss(x,y)
            loss=ce
            if use_ul and any(banks.values()) and step % INTERVAL == 0:
                batch, counts = balanced_batch(banks, aux_rng)
                for mode, n_mode in counts.items():
                    exposure[mode] += n_mode
                # Keep CE dropout random stream matched between arms.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(770000+1000*epoch+step)
                    ul=unlikelihood(model,batch)
                loss=ce+WEIGHT*ul
                aux_total+=float(ul.detach())*len(batch)
                aux_count+=len(batch)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            n=int(y.ne(-100).sum())
            total+=float(ce.detach())*n
            count+=n
            if step%100==0:
                print(json.dumps({"arm":a.arm,"epoch":epoch,"step":step,"steps":len(loader),
                                  "train_nll":total/count,"aux_nll":aux_total/aux_count if aux_count else None}),flush=True)
        result=metrics(model,tok,groups,dev)
        result.update(arm=a.arm,epoch=epoch,train_nll=total/count,
                      aux_loss=aux_total/aux_count if aux_count else None,aux_targets=aux_count,
                      mining=refreshes, aux_targets_by_mode=exposure, steps=len(loader))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        save_checkpoint(out/("epoch_%02d.pt"%epoch),model,tok,
                        dict(meta,version=VERSION,arm=a.arm,epoch=epoch,signature=sig))
        write_json(out/("metrics_%02d.json"%epoch),result)
        atomic_state(torch,latest,{"signature":sig,"epoch":epoch,"model":model.state_dict(),
                     "optimizer":optimizer.state_dict(),"rng":torch.get_rng_state()})
    print("Training finished:",out,flush=True)


def compare(a,p):
    from papiti_lm.model import load_checkpoint
    ref,tok,meta,groups,dev,known,seq,selected,rows,sig=p
    common = sig
    models=[("reference",ref)]
    for arm in ("control","unlikelihood"):
        model,ct,md=load_checkpoint(a.output_dir/arm/("epoch_%02d.pt"%a.epoch))
        if md.get("signature")!=dict(common,arm=arm) or md.get("epoch")!=a.epoch or (ct.characters,ct.merges)!=(tok.characters,tok.merges):
            raise ValueError("checkpoint mismatch: "+arm)
        models.append((arm,model))
    rng=random.Random(76091)
    samples={}
    for lang in PROMPTS:
        group=[r for r in rows["valid"] if r["lang"]==lang and UNK not in tok.encode(r["text"])]
        samples[lang]=rng.sample(group,min(64,len(group)))
    results=[]
    review=[]
    for name,model in models:
        records=[]
        summary={}
        for lang in PROMPTS:
            for temp,seed in ((0.,42),(.8,2026)):
                group=[]
                for prefix in dict.fromkeys((*PREFIXES[lang],*NEW_PREFIXES[lang])):
                    if UNK in tok.encode(prefix):
                        continue
                    r=trace(model,tok,PROMPTS[lang],prefix,temp,seed)
                    r.update(lang=lang,prefix=prefix,temperature=temp,seed=seed,
                             exact_training_match=key(r["output"]) in known)
                    group.append(r)
                opp=sum(max(0,r["new_token_count"]-2) for r in group)
                repeats=sum(r["repeated_trigrams"] for r in group)
                summary[lang+"/"+str(temp)]={"n":len(group),"eos":sum(r["eos"] for r in group),
                    "empty":sum(r["new_token_count"]==0 for r in group),
                    "repeat_cases":sum(r["repeated_trigrams"]>0 for r in group),
                    "repeat_trigrams":repeats,"repeat_rate":repeats/opp if opp else None,
                    "loop_cases":sum(bool(list(loop_hits(r["generated_token_ids"]))) for r in group),
                    "exact_training_matches":sum(r["exact_training_match"] for r in group)}
                records.extend(group)
        result={"model":name,**metrics(model,tok,groups,dev),"generation":summary,
                "validation_rollouts":{l:rollout_audit(model,tok,samples[l],24) for l in PROMPTS}}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        results.append(dict(result,records=records))
        review.extend((name,i,r) for i,r in enumerate(records))
    write_json(a.output_dir/("compare_epoch_%02d.json"%a.epoch),
               {"results":results,"signature":common,"sealed_test_read":False,
                "primary_metrics":["en/0.0 repeat_rate","en/0.8 repeat_rate"],
                "limitations":"Single training/evaluation seed per mode, dynamic English dual-mode mining, heuristic loop labels, no human fluency judgments. Development diagnostics and validation prefixes are not independent tests."})
    random.Random(77123).shuffle(review)
    blind=[]
    mapping={}
    for j,(name,i,r) in enumerate(review):
        ident="R%03d"%j
        mapping[ident]={"model":name,"case":i}
        blind.append({"id":ident,"lang":r["lang"],"prefix":r["prefix"],"output":r["output"],
                      "grammar_ok":None,"complete":None,"coherent":None,"natural":None})
    write_json(a.output_dir/("blind_review_%02d.json"%a.epoch),blind)
    write_json(a.output_dir/("blind_key_%02d.json"%a.epoch),mapping)
    print("Reports saved:",a.output_dir,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","compare"))
    p.add_argument("--arm",choices=("control","unlikelihood"))
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--start-checkpoint", type=Path, default=START)
    p.add_argument("--mine-per-refresh", type=int, default=64,
                   help="English training prefixes per mode per refresh (total rollouts are twice this)")
    p.add_argument("--refresh-steps", type=int, default=100)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--epoch",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    p.set_defaults(per_language=2500, author_cap=.15, mine_per_language=128)
    a=p.parse_args()
    if not 1 <= a.mine_per_refresh <= 1000 or a.refresh_steps < 1:
        p.error("mine-per-refresh must be 1..1000 and refresh-steps must be positive")
    if not 1 <= a.epochs <= 3 or not 1 <= a.epoch <= 3:
        p.error("epochs/epoch must be 1..3")
    if a.mode=="train" and not a.arm:
        p.error("train requires --arm")
    prepared=prepare(a)
    if a.mode == "train":
        train(a,prepared)
    else:
        compare(a,prepared)


if __name__=="__main__":
    main()
