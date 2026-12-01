"""v0.7.6 stage 1: isolate author-balanced natural sentence sampling.

Control and balanced arms start from the same v073 weights and vocabulary.
Same number of fresh examples per language, same replay, seed, noise, LR,
batch size and epoch budget. Different selected texts and token counts.
No name blacklist, runtime changes, or sealed-test access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from papiti_lm.corpus import UNK
from scripts.train_papiti_foundation import PROMPTS, examples, key, digest, atomic_state
from scripts.train_papiti_v075 import ROOT, REFERENCE, dataset, write_json
from scripts.train_papiti_v075_warm import prepare as warm_prepare, metrics, SEED, BATCH, LR, NOISE
from scripts.train_papiti_robust import corrupt_context
from scripts.eval_papiti_robust import PREFIXES, trace
from papiti_lm.completion_curriculum import NEW_PREFIXES
from scripts.audit_papiti_v075 import describe, rollout_audit

OUT=Path("artifacts/papiti_v076_balance")
AUTHOR_CAP=.15


def author(r):
    # Missing attribution is a separate conservative group, not a real author.
    return r.get("author") or "(unattributed)"


def select(group,n,seed,balanced,cap=AUTHOR_CAP):
    if not 0<cap<=1 or not 1<=n<=len(group):
        raise ValueError("invalid sampling settings")
    ordered=sorted(group,key=lambda r:(str(r["id"]),key(r["text"])))
    random.Random(seed).shuffle(ordered)
    if not balanced:
        return ordered[:n]
    limit=max(1,int(n*cap))
    counts=Counter()
    picked=[]
    for r in ordered:
        who=author(r)
        if counts[who]>=limit:
            continue
        picked.append(r)
        counts[who]+=1
        if len(picked)==n:
            return picked
    raise ValueError("author cap infeasible: requested %d, selected %d; lower --per-language or explicitly relax --author-cap"%(n,len(picked)))


def prepare(a):
    ref,tok,meta,old_seq,groups,dev,prior,new,old_sig,info,payload=warm_prepare(a)
    m,rows=dataset(a.data_dir)
    by_id={(r["lang"],str(r["id"])):r for r in rows["train"]}
    if len(by_id)!=len(rows["train"]):
        raise ValueError("duplicate corpus IDs")
    fresh=[by_id[(lang,str(sid))] for lang,sid in payload["fresh_ids"]]
    replay=[by_id[(lang,str(sid))] for lang,sid in payload["replay_ids"]]
    # v075 warm_prepare orders fresh examples, then original replay, then
    # grammar positives. Preserve the latter two sequences exactly in both arms.
    replay_seq=old_seq[len(fresh):]
    if len(replay_seq)!=len(replay)+len(payload["grammar_train"]):
        raise ValueError("unexpected replay ordering")
    arms={}
    for arm in ("control","balanced"):
        selected=[]
        for i,lang in enumerate(PROMPTS):
            group=[r for r in fresh if r["lang"]==lang]
            selected.extend(select(group,a.per_language,76042+i,arm=="balanced",a.author_cap))
        seq=[tok.sequence(x,ref.config.context) for x in examples(selected)]+replay_seq
        if any(UNK in x or UNK in y for x,y in seq):
            raise ValueError("unknown token in training")
        ids=[[r["lang"],r["id"]] for r in selected]
        sig={"version":"v0.7.6-balance","arm":arm,"parent":old_sig,
             "script_sha256":digest(Path(__file__)),"per_language":a.per_language,
             "author_cap":a.author_cap,
             "selected_sha256":hashlib.sha256(json.dumps(ids,ensure_ascii=False).encode()).hexdigest(),
             "seed":SEED,"batch":BATCH,"lr":LR,"noise_rate":NOISE}
        details={"arm":arm,"fresh_count":len(selected),"replay_count":len(replay),
                 "grammar_count":len(payload["grammar_train"]),
                 "train_count":len(seq),"train_target_tokens":sum(sum(t!=-100 for t in y) for _,y in seq),
                 "fresh_stats":describe(selected,tok),
                 "natural_with_replay_stats":describe(selected+replay,tok),"signature":sig}
        arms[arm]=(seq,sig,details,ids,{key(r["text"]) for r in selected})
    return ref,tok,meta,groups,dev,prior,arms,rows


def train(a,p):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint
    model,tok,meta,groups,dev,prior,arms,rows=p
    seq,sig,details,ids,known=arms[a.arm]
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
    write_json(out/"selection.json",dict(details,selected_ids=ids))
    print(json.dumps(dict(details,start_epoch=start),ensure_ascii=False),flush=True)
    for epoch in range(start,a.epochs+1):
        rng=random.Random(76100+epoch)
        noisy=[]
        changed=0
        for x,y in seq:
            z,n=corrupt_context(x,y,rng,NOISE)
            noisy.append((z,y))
            changed+=n
        loader=DataLoader(noisy,batch_size=BATCH,shuffle=True,collate_fn=_collate,
                          generator=torch.Generator().manual_seed(SEED+epoch))
        model.train()
        total,count=0.,0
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
                print(json.dumps({"arm":a.arm,"epoch":epoch,"step":step,"steps":len(loader),
                                  "train_nll":total/count}),flush=True)
        result=metrics(model,tok,groups,dev)
        result.update(arm=a.arm,epoch=epoch,train_nll=total/count,changed_input_tokens=changed)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        save_checkpoint(out/("epoch_%02d.pt"%epoch),model,tok,
                        dict(meta,version="v0.7.6-balance",arm=a.arm,epoch=epoch,signature=sig))
        write_json(out/("metrics_%02d.json"%epoch),result)
        atomic_state(torch,latest,{"signature":sig,"epoch":epoch,"model":model.state_dict(),
                     "optimizer":optimizer.state_dict(),"rng":torch.get_rng_state()})
    print("Training finished:",out,flush=True)


def compare(a,p):
    from papiti_lm.model import load_checkpoint
    model,tok,meta,groups,dev,prior,arms,rows=p
    models=[("reference",model,set())]
    for arm in ("control","balanced"):
        path=a.output_dir/arm/("epoch_%02d.pt"%a.epoch)
        m,t,md=load_checkpoint(path)
        if (md.get("signature")!=arms[arm][1] or md.get("epoch")!=a.epoch
            or (t.characters,t.merges)!=(tok.characters,tok.merges)):
            raise ValueError("checkpoint mismatch: "+arm)
        models.append((arm,m,arms[arm][4]))
    rng=random.Random(76091)
    fresh_eval={}
    for lang in PROMPTS:
        group=[r for r in rows["valid"] if r["lang"]==lang and UNK not in tok.encode(r["text"])]
        fresh_eval[lang]=rng.sample(group,min(64,len(group)))
    results=[]
    for name,m,known in models:
        scores=metrics(m,tok,groups,dev)
        records=[]
        for lang in PROMPTS:
            for prefix in dict.fromkeys((*PREFIXES[lang],*NEW_PREFIXES[lang])):
                if UNK in tok.encode(prefix):
                    continue
                for temp,seed in ((0.,42),(.8,2026)):
                    r=trace(m,tok,PROMPTS[lang],prefix,temp,seed)
                    r.update(lang=lang,prefix=prefix,temperature=temp,seed=seed,
                             exact_copy=key(r["output"]) in (prior|known),
                             human_fluent=None,human_complete=None,human_coherent=None)
                    records.append(r)
        summary={}
        for lang in PROMPTS:
            for temp in (0.,.8):
                group=[r for r in records if r["lang"]==lang and r["temperature"]==temp]
                n=len(group)
                opp=sum(max(0,r["new_token_count"]-2) for r in group)
                repeats=sum(r["repeated_trigrams"] for r in group)
                summary[lang+"/"+str(temp)]={"n":n,"eos":sum(r["eos"] for r in group),
                    "empty":sum(r["new_token_count"]==0 for r in group),
                    "repeat_cases":sum(r["repeated_trigrams"]>0 for r in group),
                    "repeat_trigrams":repeats,"repeat_rate":repeats/opp if opp else None,
                    "exact_copies":sum(r["exact_copy"] for r in group)}
        rollouts={lang:rollout_audit(m,tok,fresh_eval[lang],24) for lang in PROMPTS}
        result={"model":name,**scores,"generation":summary,"validation_rollouts":rollouts}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        results.append(dict(result,records=records))
    write_json(a.output_dir/("compare_epoch_%02d.json"%a.epoch),
               {"results":results,"sealed_test_read":False,
                "limitations":"Author selection only; token counts may differ. Same single seed; natural corpus quality not human verified. Prior diagnostic and validation prefixes are development data. Both pair score conventions have length biases."})
    # Randomized anonymized review sheet for actual generation. Model mapping
    # is kept in a separate file; never train on these outputs or review labels.
    review=[]
    mapping={}
    for result in results:
        for i,r in enumerate(result["records"]):
            review.append((result["model"],i,r))
    rng=random.Random(76123)
    rng.shuffle(review)
    blinded=[]
    for j,(name,i,r) in enumerate(review):
        ident="R%03d"%j
        mapping[ident]={"model":name,"case":i}
        blinded.append({"id":ident,"lang":r["lang"],"prefix":r["prefix"],
                       "output":r["output"],"grammar_ok":None,"complete":None,
                       "coherent":None,"natural":None})
    write_json(a.output_dir/("blind_review_%02d.json"%a.epoch),blinded)
    write_json(a.output_dir/("blind_key_%02d.json"%a.epoch),mapping)
    print("Reports saved:",a.output_dir,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","train","compare"))
    p.add_argument("--arm",choices=("control","balanced"))
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--per-language",type=int,default=2500)
    p.add_argument("--author-cap",type=float,default=AUTHOR_CAP)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--epoch",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 500<=a.per_language<=5000 or not .05<=a.author_cap<=1:
        p.error("per-language 500..5000; author-cap .05..1")
    if not 1<=a.epochs<=3 or not 1<=a.epoch<=3:
        p.error("epochs/epoch 1..3")
    if a.mode=="train" and not a.arm:
        p.error("train requires --arm")
    prepared=prepare(a)
    if a.mode=="prepare":
        details={arm:val[2] for arm,val in prepared[6].items()}
        write_json(a.output_dir/"prepared.json",details)
        print(json.dumps(details,ensure_ascii=False),flush=True)
    elif a.mode=="train":
        train(a,prepared)
    else:
        compare(a,prepared)


if __name__=="__main__":
    main()
