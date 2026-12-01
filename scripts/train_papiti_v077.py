"""v0.7.7: fixed-reference rollout unlikelihood pilot, with existing noisy CE.

Both arms use the v076 control corpus and identical noisy CE updates.
Mine negative targets only from training-derived autoregressive prefixes.
No evaluation completions, runtime penalties, word blacklist or test access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from papiti_lm.corpus import RESERVED, UNK
from scripts.train_papiti_foundation import PROMPTS, key, digest, atomic_state
from scripts.train_papiti_v075 import ROOT, REFERENCE, write_json
from scripts.train_papiti_v075_warm import metrics, SEED, BATCH, LR, NOISE
from scripts.train_papiti_v076 import prepare as balance_prepare
from scripts.train_papiti_robust import corrupt_context
from scripts.eval_papiti_robust import PREFIXES, trace
from scripts.audit_papiti_v075 import rollout_audit
from papiti_lm.completion_curriculum import NEW_PREFIXES

OUT=Path("artifacts/papiti_v077_unlikelihood")
VERSION="v0.7.7-unlikelihood"
WEIGHT=.1
INTERVAL=4
AUX_BATCH=8


def loop_hits(ids):
    """Yield final-token positions and repeated adjacent blocks.
    Require 3 consecutive identical blocks, at least 6 tokens in all.
    Single-token loops require 6 consecutive occurrences.
    """
    for end in range(6,len(ids)+1):
        for width in range(1,min(8,end//3)+1):
            copies=max(3,(6+width-1)//width)
            if end<copies*width:
                continue
            block=tuple(ids[end-width:end])
            if any(t<RESERVED for t in block):
                continue
            if tuple(ids[end-copies*width:end])==block*copies:
                yield end-1,block
                break


def prefix_of(text):
    matches=list(re.finditer(r"\S+\s+",text))
    if not matches:
        return ""
    return text[:matches[min(1,len(matches)-1)].end()]


def prepare(a):
    ref,tok,meta,groups,dev,prior,arms,rows=balance_prepare(a)
    seq,sig,details,ids,known=arms["control"]
    by_id={(r["lang"],str(r["id"])):r for r in rows["train"]}
    selected=[by_id[(lang,str(sid))] for lang,sid in ids]
    signature={"version":VERSION,"parent":sig,"script_sha256":digest(Path(__file__)),
               "weight":WEIGHT,"interval":INTERVAL,"aux_batch":AUX_BATCH,
               "mine_per_language":a.mine_per_language,"seed":SEED}
    return ref,tok,meta,groups,dev,prior|known,seq,selected,rows,signature


def bank_digest(bank):
    return hashlib.sha256(json.dumps(bank,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def mine(a,p):
    ref,tok,meta,groups,dev,known,seq,selected,rows,sig=p
    # Exclude every repeated block observed in clean training responses.
    natural=set()
    for x,y in seq:
        answer=[t for t in y if t>=RESERVED]
        natural.update(block for _,block in loop_hits(answer))
    # Evaluation prefixes are exclusion-only; none are fed into mining.
    excluded={lang:{key(s) for s in (*PREFIXES[lang],*NEW_PREFIXES[lang])}
              for lang in PROMPTS}
    for r in rows["valid"]+rows["old_valid"]:
        excluded[r["lang"]].add(key(prefix_of(r["text"])))
    bank=[]
    counts={}
    seen=set()
    for i,lang in enumerate(PROMPTS):
        candidates=sorted([r for r in selected if r["lang"]==lang],
                          key=lambda r:str(r["id"]))
        random.Random(77001+i).shuffle(candidates)
        used=set()
        tried=0
        hits=0
        for r in candidates:
            prefix=prefix_of(r["text"])
            k=key(prefix)
            if not k or k in excluded[lang] or k in used or UNK in tok.encode(prefix):
                continue
            used.add(k)
            tried+=1
            result=trace(ref,tok,PROMPTS[lang],prefix,0.,77042,max_tokens=80)
            prefix_ids=tok.encode(prefix)
            generated=result["generated_token_ids"]
            response=prefix_ids+generated
            original=tok.encode(r["text"])
            prompt=tok.prompt(PROMPTS[lang])
            kept=0
            for pos,block in loop_hits(response):
                if pos<len(prefix_ids) or block in natural:
                    continue
                # Do not penalize a matching known continuation.
                if original[:pos+1]==response[:pos+1]:
                    continue
                context=prompt+response[:pos]
                bad=response[pos]
                if len(context)>ref.config.context:
                    continue
                ident=(tuple(context),bad)
                if ident in seen:
                    continue
                seen.add(ident)
                bank.append({"lang":lang,"source_id":str(r["id"]),"context":context,"bad":bad})
                hits+=1
                kept+=1
                if kept>=2:
                    break
            if tried%32==0:
                print(json.dumps({"mine_lang":lang,"rollouts":tried,"negative_targets":hits}),flush=True)
            if tried>=a.mine_per_language:
                break
        counts[lang]={"rollouts":tried,"negative_targets":hits}
    if len(bank)<8 or len({(r["lang"],r["source_id"]) for r in bank})<4:
        raise ValueError("too few confirmed loop targets; increase --mine-per-language and use a new output directory")
    report={"signature":sig,"bank_sha256":bank_digest(bank),"counts":counts,
            "natural_blocks_excluded":len(natural),"bank":bank}
    path=a.output_dir/"negative_bank.json"
    if path.exists():
        raise ValueError("bank already exists; use a new output directory for re-mining")
    write_json(path,report)
    print(json.dumps({k:v for k,v in report.items() if k!="bank"}),flush=True)


def load_bank(a,p):
    report=json.loads((a.output_dir/"negative_bank.json").read_text())
    if report["signature"]!=p[-1] or report["bank_sha256"]!=bank_digest(report["bank"]):
        raise ValueError("negative bank signature mismatch")
    return report["bank"],dict(p[-1],bank_sha256=report["bank_sha256"])


def unlikelihood(model,batch):
    import torch
    from papiti_lm.corpus import PAD
    lengths=torch.tensor([len(r["context"]) for r in batch])
    x=torch.full((len(batch),int(lengths.max())),PAD,dtype=torch.long)
    for i,r in enumerate(batch):
        x[i,:lengths[i]]=torch.tensor(r["context"],dtype=torch.long)
    logits=model(x)[torch.arange(len(batch)),lengths-1]
    bad=torch.tensor([r["bad"] for r in batch])
    # Stable -log(1-p_bad) via logsumexp of all other classes.
    mask=torch.zeros_like(logits,dtype=torch.bool).scatter_(1,bad[:,None],True)
    other=logits.masked_fill(mask,-float("inf"))
    return (logits.logsumexp(-1)-other.logsumexp(-1)).mean()


def train(a,p):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint
    model,tok,meta,groups,dev,known,seq,selected,rows,sig=p
    bank,common=load_bank(a,p)
    sig=dict(common,arm=a.arm)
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
    print(json.dumps({"arm":a.arm,"train_count":len(seq),"bank_size":len(bank),"signature":sig}),flush=True)
    for epoch in range(start,a.epochs+1):
        rng=random.Random(76100+epoch)
        noisy=[(corrupt_context(x,y,rng,NOISE)[0],y) for x,y in seq]
        loader=DataLoader(noisy,batch_size=BATCH,shuffle=True,collate_fn=_collate,
                          generator=torch.Generator().manual_seed(SEED+epoch))
        aux_rng=random.Random(77100+epoch)
        order=list(range(len(bank)))
        aux_rng.shuffle(order)
        cursor=0
        model.train()
        total=count=aux_total=aux_count=0
        for step,(x,y) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True)
            ce=model.loss(x,y)
            loss=ce
            if a.arm=="unlikelihood" and step%INTERVAL==0:
                batch=[]
                for _ in range(min(AUX_BATCH,len(bank))):
                    if cursor==len(order):
                        aux_rng.shuffle(order)
                        cursor=0
                    batch.append(bank[order[cursor]])
                    cursor+=1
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
                      aux_loss=aux_total/aux_count if aux_count else None,aux_targets=aux_count)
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
    _,common=load_bank(a,p)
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
                "limitations":"Single seed, fixed reference mining, heuristic loop labels, no human fluency judgments. Development diagnostics and validation prefixes are not independent tests."})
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
    p.add_argument("mode",choices=("mine","train","compare"))
    p.add_argument("--arm",choices=("control","unlikelihood"))
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--mine-per-language",type=int,default=128)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--epoch",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    p.set_defaults(per_language=2500,author_cap=.15)
    a=p.parse_args()
    if not 32<=a.mine_per_language<=1000 or not 1<=a.epochs<=3 or not 1<=a.epoch<=3:
        p.error("mine-per-language 32..1000; epochs/epoch 1..3")
    if a.mode=="train" and not a.arm:
        p.error("train requires --arm")
    prepared=prepare(a)
    if a.mode=="mine":
        mine(a,prepared)
    elif a.mode=="train":
        train(a,prepared)
    else:
        compare(a,prepared)


if __name__=="__main__":
    main()
