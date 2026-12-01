"""v0.7.5 warm-start pilot: retain v073 grammar weights and tokenizer.

Train on new encodable natural sentences plus balanced original replay
and prior grammar positives. No runtime rules, no frozen-test scoring.
Do not change existing scratch-arm scripts or checkpoint signatures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from papiti_lm.corpus import Example, UNK
from papiti_lm.grammar_curriculum import Pair, eligible_pairs
from papiti_lm.completion_curriculum import diagnostics, NEW_PREFIXES
from scripts.train_papiti_foundation import (
    PROMPTS, examples, key, digest, load_split, atomic_state,
)
from scripts.train_papiti_robust import corrupt_context
from scripts.eval_papiti_robust import PREFIXES, trace
from scripts.train_papiti_grammar import pair_scores
from scripts.train_papiti_v075 import (
    ROOT, OLD, REFERENCE, CachedTokenizer, dataset, encode_rows, score, write_json,
)

OUT=Path("artifacts/papiti_v075_warm")
SEED, BATCH, LR, NOISE = 42, 24, .0001, .08


def choose_rows(expanded, base, tok, context, excluded):
    """Select all possible new rows, balanced across languages after filtering."""
    known={key(r["text"]) for r in base}
    candidates={l:[] for l in PROMPTS}
    rejected=Counter()
    for r in expanded:
        ident=key(r["text"])
        lang=r["lang"]
        if ident in known:
            continue
        if ident in excluded:
            rejected[lang+"/overlap"]+=1
            continue
        ids=tok.encode(r["text"])
        if UNK in ids or len(tok.prompt(PROMPTS[lang]))+len(ids)>context:
            rejected[lang+"/unknown_or_length"]+=1
            continue
        candidates[lang].append(r)
    n=min(len(v) for v in candidates.values())
    if n<1000:
        raise ValueError("insufficient balanced fresh data: "+str({l:len(v) for l,v in candidates.items()}))
    rng=random.Random(SEED)
    fresh=[]
    for lang in PROMPTS:
        group=sorted(candidates[lang],key=lambda r:(str(r["id"]),key(r["text"])))
        fresh.extend(rng.sample(group,n))
    return fresh,dict(rejected),{l:len(v) for l,v in candidates.items()}


def prepare(a):
    import torch
    from papiti_lm.model import load_checkpoint
    torch.set_num_threads(min(4,torch.get_num_threads()))
    m,rows=dataset(a.data_dir)
    old=json.loads((OLD/"manifest.json").read_text(encoding="utf-8"))
    if m["source_manifest_sha256"]!=digest(OLD/"manifest.json"):
        raise ValueError("expanded corpus source mismatch")
    base=load_split(OLD,old,"train")
    old_valid=load_split(OLD,old,"valid")
    model,raw_tok,meta=load_checkpoint(a.reference)
    if (meta.get("version"),meta.get("arm"),meta.get("epoch"))!=("v0.7.3-grammar","grammar",3):
        raise ValueError("expected v073 grammar epoch 3")
    if (meta["signature"]["train"]!=old["splits"]["train"]["sha256"]
            or meta["signature"]["valid"]!=old["splits"]["valid"]["sha256"]):
        raise ValueError("reference data mismatch")
    tok=CachedTokenizer(raw_tok.characters,raw_tok.merges)
    known={key(r["text"]) for r in base}
    held={key(r["text"]) for r in rows["valid"]+rows["old_valid"]}
    if {key(r["text"]) for r in old_valid}!={key(r["text"]) for r in rows["old_valid"]}:
        raise ValueError("old validation mismatch")
    if not known.issubset({key(r["text"]) for r in rows["train"]}):
        raise ValueError("missing original train rows")
    if known&held:
        raise ValueError("original training overlap")
    old_held={key(r["text"]) for r in old_valid}
    grammar=eligible_pairs(tok,"train",known|old_held)
    gkeys={key(s) for p in grammar for s in (p.good,p.bad)}
    if gkeys&held:
        raise ValueError("prior grammar overlaps expanded validation")
    old_dev=eligible_pairs(tok,"dev",known|old_held|gkeys)
    dev=[]
    seen=known|gkeys|held
    for bank,pairs in (("old",old_dev),("new",list(diagnostics()))):
        for p in pairs:
            k={key(p.good),key(p.bad)}
            if len(k)!=2 or k&seen or any(UNK in tok.encode(s) for s in (p.good,p.bad)):
                continue
            dev.append(Pair(p.lang,bank+"/"+p.family,p.good,p.bad))
            seen.update(k)
    excluded=seen|{key(s) for p in (*old_dev,*diagnostics()) for s in (p.good,p.bad)}
    fresh,dropped,available=choose_rows(rows["train"],base,tok,model.config.context,excluded)
    # Use only half of the old foundation per language; all prior grammar positives.
    # The model has already seen the full original foundation repeatedly.
    rng=random.Random(SEED)
    replay=[]
    for lang in PROMPTS:
        group=[r for r in base if r["lang"]==lang]
        replay.extend(rng.sample(group,min(2250,len(group))))
    records=examples(fresh+replay)
    records.extend(Example("grammar-"+p.family,PROMPTS[p.lang],p.good) for p in grammar)
    seq=[tok.sequence(x,model.config.context) for x in records]
    if any(UNK in x or UNK in y for x,y in seq):
        raise ValueError("unknown training token")
    payload={"fresh_ids":[[r["lang"],r["id"]] for r in fresh],
             "replay_ids":[[r["lang"],r["id"]] for r in replay],
             "grammar_train":[p.good for p in grammar],
             "diagnostics":[[p.lang,p.family,p.good,p.bad] for p in dev]}
    sig={"reference_sha256":digest(a.reference),
         "train":m["splits"]["train"]["sha256"],"valid":m["splits"]["valid"]["sha256"],
         "old_valid":m["splits"]["old_valid"]["sha256"],
         "selection_sha256":hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
         "script_sha256":digest(Path(__file__)),"seed":SEED,"batch":BATCH,"lr":LR,"noise_rate":NOISE}
    info={"version":"v0.7.5-warm","fresh_by_lang":dict(Counter(r["lang"] for r in fresh)),
          "available_fresh":available,"dropped_fresh":dropped,"replay":len(replay),
          "grammar_replay":len(grammar),"train_sentences":len(records),
          "train_target_tokens":sum(sum(t!=-100 for t in y) for _,y in seq),
          "vocab":tok.vocab_size,"parameters":sum(p.numel() for p in model.parameters()),
          "diagnostic_counts":dict(Counter(p.lang+"/"+p.family for p in dev)),
          "signature":sig,"sealed_test_scored":False}
    # Same old tokenizer, so evaluate identical full sets and the known-only subsets.
    groups={s:encode_rows(tok,rows[s]) for s in ("valid","old_valid")}
    groups.update({s+"_known":encode_rows(tok,[r for r in rows[s] if UNK not in tok.encode(r["text"])])
                   for s in ("valid","old_valid")})
    prior=known|{key(p.good) for p in grammar}
    new={key(r["text"]) for r in fresh}
    return model,tok,meta,seq,groups,dev,prior,new,sig,info,payload


def metrics(model,tok,groups,dev):
    return {"validation":score(model,groups),"grammar_diagnostics":pair_scores(model,tok,dev)}


def train(a,prepared):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint
    model,tok,meta,seq,groups,dev,prior,new,sig,info,payload=prepared
    out=a.output_dir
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
    write_json(out/"selection.json",dict(info,**payload))
    print(json.dumps(dict(info,start_epoch=start),ensure_ascii=False),flush=True)
    if start==1:
        baseline=metrics(model,tok,groups,dev)
        write_json(out/"baseline.json",baseline)
        print(json.dumps({"model":"reference",**baseline},ensure_ascii=False),flush=True)
    for epoch in range(start,a.epochs+1):
        rng=random.Random(75100+epoch)
        noisy=[(corrupt_context(x,y,rng,NOISE)[0],y) for x,y in seq]
        loader=DataLoader(noisy,batch_size=BATCH,shuffle=True,collate_fn=_collate,
                          generator=torch.Generator().manual_seed(SEED+epoch))
        total,count=0.,0
        model.train()
        for step,(x,y) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            loss=model.loss(x,y)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            n=int(y.ne(-100).sum())
            total+=float(loss.detach())*n
            count+=n
            if step%100==0:
                print(json.dumps({"epoch":epoch,"step":step,"steps":len(loader),
                                  "train_nll":total/count}),flush=True)
        result=metrics(model,tok,groups,dev)
        result.update(epoch=epoch,train_nll=total/count)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        save_checkpoint(out/("epoch_%02d.pt"%epoch),model,tok,
                        dict(meta,version="v0.7.5-warm",arm="warm",epoch=epoch,signature=sig,
                             macro_char_nll=result["validation"]["valid"]["macro_char_nll"]))
        write_json(out/("metrics_%02d.json"%epoch),result)
        atomic_state(torch,latest,{"signature":sig,"epoch":epoch,"model":model.state_dict(),
                     "optimizer":optimizer.state_dict(),"rng":torch.get_rng_state()})
    print("Training finished:",out,flush=True)


def compare(a,prepared):
    from papiti_lm.model import load_checkpoint
    model,tok,meta,seq,groups,dev,prior,new,sig,info,payload=prepared
    candidate,ctok,cmeta=load_checkpoint(a.output_dir/("epoch_%02d.pt"%a.epoch))
    if (cmeta.get("version")!="v0.7.5-warm" or cmeta.get("signature")!=sig
            or cmeta.get("epoch")!=a.epoch
            or (ctok.characters,ctok.merges)!=(tok.characters,tok.merges)):
        raise ValueError("candidate mismatch")
    results=[]
    for name,m in (("reference",model),("warm",candidate)):
        scores=metrics(m,tok,groups,dev)
        records=[]
        for lang in PROMPTS:
            for prefix in dict.fromkeys((*PREFIXES[lang],*NEW_PREFIXES[lang])):
                if UNK in tok.encode(prefix):
                    continue
                for temp,seed in ((0.,42),(.8,2026)):
                    r=trace(m,tok,PROMPTS[lang],prefix,temp,seed)
                    ident=key(r["output"])
                    r.update(lang=lang,prefix=prefix,temperature=temp,seed=seed,
                             exact_prior_copy=ident in prior,exact_new_match=ident in new,
                             exact_copy=ident in prior or (name=="warm" and ident in new),
                             human_fluent=None,human_complete=None,human_coherent=None)
                    records.append(r)
                    print(json.dumps({"model":name,**{k:v for k,v in r.items()
                          if k not in ("generated_token_ids","generated_pieces")}},ensure_ascii=False),flush=True)
        opportunities=sum(max(0,r["new_token_count"]-2) for r in records)
        repeats=sum(r["repeated_trigrams"] for r in records)
        summary={"n":len(records),"eos":sum(r["eos"] for r in records),
                 "empty_continuations":sum(r["new_token_count"]==0 for r in records),
                 "repeated_cases":sum(r["repeated_trigrams"]>0 for r in records),
                 "repeat_trigrams":repeats,"repeat_rate":repeats/opportunities if opportunities else None,
                 "exact_copies":sum(r["exact_copy"] for r in records)}
        print(json.dumps({"model":name,**scores,"generation":summary},ensure_ascii=False),flush=True)
        results.append({"model":name,**scores,"generation":summary,"records":records})
    report=a.output_dir/("compare_epoch_%02d.json"%a.epoch)
    write_json(report,{"results":results,"signature":sig,"human_review_required":True,
                       "sealed_test_scored":False})
    print("Report saved:",report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","train","compare"))
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--epoch",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.epochs<=3 or not 1<=a.epoch<=3:
        p.error("pilot permits 1..3 epochs")
    prepared=prepare(a)
    if a.mode=="prepare":
        write_json(a.output_dir/"prepared.json",dict(prepared[-2],**prepared[-1]))
        print(json.dumps(prepared[-2],ensure_ascii=False),flush=True)
    elif a.mode=="train":
        train(a,prepared)
    else:
        compare(a,prepared)


if __name__=="__main__":
    main()
