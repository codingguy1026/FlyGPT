"""v0.8.1: context contrast + foundation retention, resumable CPU training.

Both arms use identical positive context examples and replay. Both use a
frozen v0794 teacher on a subset of clean replay targets. B alone receives
matched context/continuation ranking loss. All generation remains unfiltered.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from papiti_lm.corpus import RESERVED, UNK
from papiti_lm import context_curriculum_v081 as bank
from scripts import train_papiti_v080 as prev
from scripts import train_papiti_v0793 as prior
from scripts import train_papiti_v0794 as verbs
from scripts.train_papiti_foundation import PROMPTS, digest, key, atomic_state
from scripts.train_papiti_v075 import ROOT, REFERENCE, write_json
from scripts.train_papiti_v075_warm import BATCH, NOISE, SEED, metrics
from scripts.train_papiti_robust import corrupt_context
from scripts.train_papiti_v077 import bank_digest
from scripts.train_papiti_grammar import pair_scores
from scripts.audit_papiti_v075 import rollout_audit

VERSION = "v0.8.1-context-contrast"
OUT = Path("artifacts/papiti_v081_context")
START = prev.OUT/"context"/"epoch_01.pt"
ARMS = ("control","context")
LR = .00003
QUADS_PER_LANG = 500
SAVE_EVERY = 25
AUX_INTERVAL = 4
AUX_BATCH = 4
KL_WEIGHT = .15
RANK_WEIGHT = .25
MARGIN = .15

def valid_quad(tok,r,held,limit):
    cs,ts=r["contexts"],r["targets"]
    if len({key(t) for t in cs+ts})!=4:
        return False
    if {key(t) for t in cs+ts} & held:
        return False
    if {key(c+" "+t) for c in cs for t in ts} & held:
        return False
    return all(prev.eligible(tok,r["lang"],c,t,limit) for c in cs for t in ts)

def choose_balanced(pool,n,seed):
    """Round-robin semantic families, then subjects, with deterministic shuffle."""
    rng=random.Random(seed)
    by=defaultdict(list)
    for r in pool:
        by[r["family"]].append(r)
    families=sorted(by)
    rng.shuffle(families)
    for v in by.values():
        rng.shuffle(v)
    out=[]
    seen=set()
    while len(out)<n:
        changed=False
        for f in families:
            while by[f]:
                r=by[f].pop()
                ids={key(c+" "+t) for c,t in zip(r["contexts"],r["targets"])}
                if ids & seen:
                    continue
                seen|=ids
                out.append(r)
                changed=True
                break
            if len(out)==n:
                break
        if not changed:
            break
    return out

def prepare(a):
    from papiti_lm.model import load_checkpoint
    pa=argparse.Namespace(**vars(a))
    pa.start_checkpoint=a.v0794_checkpoint
    teacher,tok,_,groups,dev,new_dev,known,rows,seqs,psig,pinfo,verbinfo=prev.prepare(pa)
    model,ct,meta=load_checkpoint(a.start_checkpoint)
    if (meta.get("version"),meta.get("arm"),meta.get("epoch"))!=(prev.VERSION,"context",1) or meta.get("signature")!=dict(psig,arm="context"):
        raise ValueError("expected matching v080 context epoch 1")
    if model.config!=teacher.config or (ct.characters,ct.merges)!=(tok.characters,tok.merges):
        raise ValueError("model/tokenizer mismatch")
    teacher.eval()
    teacher.requires_grad_(False)
    # Reuse the actual v080 positive data and full foundation replay subset.
    replay=seqs["context"][:pinfo["replay_count"]]
    old_context=seqs["context"][pinfo["replay_count"]:]
    held={key(r["text"]) for s in ("valid","old_valid") for r in rows[s]}
    held.update(key(t) for p in (*dev,*new_dev,*prior.DEV) for t in (p.good,p.bad))
    held.update(key(r["text"]) for r in verbinfo["holdout"])
    held.update(key(t) for table in (prev.DEV,bank.DEV) for q in table.values() for r in q for t in r)
    held.update(key(t) for l in PROMPTS for t in (*prior.PREFIXES[l],*prior.NEW_PREFIXES[l],*prior.FRESH[l]))
    held.update(key(c+" "+t) for r in pinfo["dev"] for c in r["contexts"] for t in r["targets"])
    prior_components={key(t) for r in pinfo["train"] for t in (r["context"],r["target"])}
    prior_full={key(r["context"]+" "+r["target"]) for r in pinfo["train"]}
    used=set(known)|prior_components|prior_full
    limit=model.config.context
    selected={}
    pool_sizes={}
    for i,lang in enumerate(PROMPTS):
        pool=[r for r in bank.candidates(lang) if valid_quad(tok,r,held|prior_full,limit)]
        pool_sizes[lang]=len(pool)
        selected[lang]=choose_balanced(pool,QUADS_PER_LANG,810100+i)
    n=min(map(len,selected.values()))
    if n<100:
        raise ValueError("insufficient encodable curriculum: "+str(pool_sizes))
    # Balance even if the inherited tokenizer cannot encode 500 per language.
    quads=[r for l in PROMPTS for r in selected[l][:n]]
    positives=[prev.continuation(tok,r["lang"],c,t,limit)
               for r in quads for c,t in zip(r["contexts"],r["targets"])]
    rank_seqs=[[prev.continuation(tok,r["lang"],c,t,limit)
                for c in r["contexts"] for t in r["targets"]] for r in quads]
    training_components={key(t) for r in quads for t in r["contexts"]+r["targets"]}
    known_full=used|{key(c+" "+t) for r in quads for c,t in zip(r["contexts"],r["targets"])}
    fresh=[]
    for l in PROMPTS:
        for c1,t1,c2,t2 in bank.DEV[l]:
            r={"lang":l,"contexts":[c1,c2],"targets":[t1,t2]}
            if valid_quad(tok,r,used|training_components,limit):
                fresh.append(r)
    if min(sum(r["lang"]==l for r in fresh) for l in PROMPTS)<2:
        raise ValueError("insufficient encodable fresh dev pairs")
    seq=replay+old_context+positives
    sig={"version":VERSION,"parent":psig,"start_sha256":digest(a.start_checkpoint),
         "teacher_sha256":digest(a.v0794_checkpoint),"script_sha256":digest(Path(__file__)),
         "curriculum_script_sha256":digest(Path(bank.__file__)),
         "seed":SEED,"batch":BATCH,"lr":LR,"noise":NOISE,"rank_interval":AUX_INTERVAL,
         "rank_batch":AUX_BATCH,"rank_weight":RANK_WEIGHT,"kl_weight":KL_WEIGHT,"margin":MARGIN,
         "replay_count":len(replay),"old_context_count":len(old_context),
         "train_count":len(seq),"quad_sha256":bank_digest(quads),"fresh_sha256":bank_digest(fresh)}
    info={"quads":quads,"fresh_dev":fresh,"previous_dev":pinfo["dev"],
          "pool_sizes":pool_sizes,"quads_per_language":n,"new_positive_examples":len(positives),
          "unique_positive_pairs":len({key(c+" "+t) for r in quads for c,t in zip(r["contexts"],r["targets"])}),
          "families":{l:len({r["family"] for r in quads if r["lang"]==l}) for l in PROMPTS},
          "fresh_dev_counts":dict(Counter(r["lang"] for r in fresh)),
          "replay_count":len(replay),"old_context_count":len(old_context),"train_count":len(seq),
          "target_tokens":sum(sum(t!=-100 for t in y) for _,y in seq),
          "limitations":"New examples are compositional synthetic scenarios, not 2000 independent natural examples. Same CE targets and retention loss for both arms; B adds ranking compute. Exact quarantine, not semantic disjointness. One training seed. Sealed test not read."}
    return model,teacher,tok,meta,groups,dev,new_dev,known_full,rows,seq,rank_seqs,sig,info,verbinfo

def batch_order(n,epoch):
    ids=list(range(n))
    random.Random(811000+epoch).shuffle(ids)
    return [ids[i:i+BATCH] for i in range(0,n,BATCH)]

def rank_loss_from_scores(scores,margin=MARGIN):
    import torch.nn.functional as F
    # scores are length-normalized log probabilities for c1/t1,c1/t2,c2/t1,c2/t2.
    # Correct target must beat the alternative for each individual context.
    a,b,c,d=scores.unbind(-1)
    return (F.softplus(margin-(a-b))+F.softplus(margin-(d-c))).mean()/2

def rank_loss(model,rank_seqs,ids):
    import torch
    from papiti_lm.cli import _collate
    x,y=_collate([s for i in ids for s in rank_seqs[i]])
    mask=y.ne(-100)
    logp=model(x).log_softmax(-1)
    score=logp.gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
    scores=score.masked_fill(~mask,0).sum(-1)/mask.sum(-1)
    return rank_loss_from_scores(scores.reshape(-1,4))

def retention_loss(model,teacher,seq,ids):
    import torch
    import torch.nn.functional as F
    from papiti_lm.cli import _collate
    x,y=_collate([seq[i] for i in ids])
    mask=y.ne(-100)
    with torch.no_grad():
        target=teacher(x)[mask].softmax(-1)
    logp=model(x)[mask].log_softmax(-1)
    return F.kl_div(logp,target,reduction="batchmean")

def state_payload(model,opt,sig,epoch,cursor,totals):
    import torch
    return {"signature":sig,"model":model.state_dict(),"optimizer":opt.state_dict(),
            "rng":torch.get_rng_state(),"epoch":epoch,"cursor":cursor,"totals":totals.copy()}

def restore(path,model,opt,sig):
    import torch
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["signature"]!=sig:
        raise ValueError("resume signature mismatch")
    model.load_state_dict(state["model"],strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return state["epoch"],state["cursor"],state["totals"]

def empty_totals():
    return {"ce_sum":0.,"tokens":0,"kl_sum":0.,"kl_steps":0,"rank_sum":0.,"rank_steps":0}

def evaluate(model,tok,groups,dev,new_dev,info,verbinfo):
    return {**metrics(model,tok,groups,dev),"new_diagnostics":pair_scores(model,tok,new_dev),
            "article_by_correct_form":prior.article_scores(model,tok,dev),
            "predicate_probe":verbs.probe(model,tok,verbinfo["holdout"]),
            "previous_context_probe":prev.context_probe(model,tok,info["previous_dev"]),
            "fresh_context_probe":prev.context_probe(model,tok,info["fresh_dev"])}

def train(a,p):
    import torch
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint,load_checkpoint
    model,teacher,tok,meta,groups,dev,new_dev,known,rows,seq,ranks,sig,info,verbinfo=p
    sig=dict(sig,arm=a.arm)
    out=a.output_dir/a.arm
    out.mkdir(parents=True,exist_ok=True)
    latest=out/"latest.pt"
    torch.manual_seed(SEED)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    if a.resume:
        if not latest.exists():
            raise ValueError("no latest.pt to resume")
        epoch,cursor,totals=restore(latest,model,opt,sig)
    else:
        if latest.exists() or any(out.glob("epoch_*.pt")):
            raise ValueError("existing run: use --resume or another output directory")
        epoch,cursor,totals=1,0,empty_totals()
        atomic_state(torch,latest,state_payload(model,opt,sig,epoch,cursor,totals))
    print(json.dumps({"arm":a.arm,"epoch":epoch,"resume_step":cursor,"epochs":a.epochs,
                      "train_count":len(seq),"signature":sig},ensure_ascii=False),flush=True)
    while epoch<=a.epochs:
        order=batch_order(len(seq),epoch)
        if not 0<=cursor<=len(order):
            raise ValueError("invalid resume cursor")
        rng=random.Random(812000+epoch)
        noisy=[(corrupt_context(x,y,rng,NOISE)[0],y) if i<info["replay_count"] else (x,y)
               for i,(x,y) in enumerate(seq)]
        model.train()
        for pos in range(cursor,len(order)):
            step=pos+1
            x,y=_collate([noisy[i] for i in order[pos]])
            opt.zero_grad(set_to_none=True)
            ce=model.loss(x,y)
            loss=ce
            if step%AUX_INTERVAL==0:
                arng=random.Random(813000+epoch*100000+step)
                replay_ids=arng.sample(range(info["replay_count"]),AUX_BATCH)
                rank_ids=arng.sample(range(len(ranks)),AUX_BATCH)
                # Eval mode removes dropout for the preference and retention
                # comparisons; gradients still flow to the student.
                model.eval()
                try:
                    kl=retention_loss(model,teacher,seq,replay_ids)
                    loss=loss+KL_WEIGHT*kl
                    totals["kl_sum"]+=float(kl.detach())
                    totals["kl_steps"]+=1
                    if a.arm=="context":
                        rank=rank_loss(model,ranks,rank_ids)
                        loss=loss+RANK_WEIGHT*rank
                        totals["rank_sum"]+=float(rank.detach())
                        totals["rank_steps"]+=1
                finally:
                    model.train()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            n=int(y.ne(-100).sum())
            totals["ce_sum"]+=float(ce.detach())*n
            totals["tokens"]+=n
            if step%SAVE_EVERY==0 or step==len(order):
                atomic_state(torch,latest,state_payload(model,opt,sig,epoch,step,totals))
                print(json.dumps({"arm":a.arm,"epoch":epoch,"step":step,"steps":len(order),
                                  "train_nll":totals["ce_sum"]/totals["tokens"],"saved":True}),flush=True)
        # End-of-epoch state was already saved before evaluation. If an
        # interruption happens here, resume repeats evaluation, not updates.
        result={"arm":a.arm,"epoch":epoch,**evaluate(model,tok,groups,dev,new_dev,info,verbinfo),
                "train_nll":totals["ce_sum"]/totals["tokens"],
                "kl_mean":totals["kl_sum"]/max(1,totals["kl_steps"]),
                "rank_mean":totals["rank_sum"]/max(1,totals["rank_steps"]),
                "steps":len(order)}
        checkpoint=out/f"epoch_{epoch:02d}.pt"
        if checkpoint.exists():
            # Loading constructs a model and consumes CPU RNG; isolate it
            # so replaying an interrupted epoch finalization is deterministic.
            with torch.random.fork_rng(devices=[]):
                _,_,md=load_checkpoint(checkpoint)
            if md.get("signature")!=sig or md.get("epoch")!=epoch:
                raise ValueError("refusing to replace unrelated checkpoint")
        save_checkpoint(checkpoint,model,tok,dict(meta,version=VERSION,arm=a.arm,epoch=epoch,signature=sig))
        write_json(out/f"metrics_{epoch:02d}.json",result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        epoch+=1
        cursor=0
        totals=empty_totals()
        atomic_state(torch,latest,state_payload(model,opt,sig,epoch,cursor,totals))
    print("Training finished:",out,flush=True)

def compare(a,p):
    from papiti_lm.model import load_checkpoint
    model,teacher,tok,meta,groups,dev,new_dev,known,rows,seq,ranks,sig,info,verbinfo=p
    models=[("reference",model),("foundation_teacher",teacher)]
    for arm in ARMS:
        m,ct,md=load_checkpoint(a.output_dir/arm/f"epoch_{a.epoch:02d}.pt")
        if md.get("signature")!=dict(sig,arm=arm) or md.get("epoch")!=a.epoch or (ct.characters,ct.merges)!=(tok.characters,tok.merges):
            raise ValueError("checkpoint mismatch "+arm)
        models.append((arm,m))
    fixed={l:list(dict.fromkeys((*prior.PREFIXES[l],*prior.NEW_PREFIXES[l]))) for l in PROMPTS}
    fresh={l:[c+" " for r in info["fresh_dev"] if r["lang"]==l for c in r["contexts"]] for l in PROMPTS}
    old={l:[c+" " for r in info["previous_dev"] if r["lang"]==l for c in r["contexts"]] for l in PROMPTS}
    rng=random.Random(76091)
    samples={}
    for l in PROMPTS:
        pool=[r for r in rows["valid"] if r["lang"]==l and UNK not in tok.encode(r["text"])]
        samples[l]=rng.sample(pool,min(64,len(pool)))
    results=[]
    review=[]
    for name,m in models:
        rec=prior.generation(m,tok,known,fixed,((0.,42),(.8,2026)))
        oldrec=prior.generation(m,tok,known,old,((0.,42),(.8,80001),(.8,80002)))
        freshrec=prior.generation(m,tok,known,fresh,((0.,42),(.8,81001),(.8,81002)))
        result={"model":name,**evaluate(m,tok,groups,dev,new_dev,info,verbinfo),
                "generation":prior.summarize_groups(rec),
                "previous_context_generation":prior.summarize_groups(oldrec),
                "fresh_context_generation":prior.summarize_groups(freshrec),
                "validation_rollouts":{l:rollout_audit(m,tok,samples[l],24) for l in PROMPTS}}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        results.append(dict(result,records=rec,previous_context_records=oldrec,fresh_context_records=freshrec))
        review.extend((name,r) for r in oldrec+freshrec)
    write_json(a.output_dir/f"compare_epoch_{a.epoch:02d}.json",{"results":results,"signature":sig,
                "curriculum":info,"sealed_test_read":False})
    random.Random(81099).shuffle(review)
    blind=[]
    mapping={}
    for i,(name,r) in enumerate(review):
        ident=f"R{i:04d}"
        mapping[ident]={"model":name,"seed":r["seed"],"temperature":r["temperature"]}
        blind.append({"id":ident,"lang":r["lang"],"context":r["prefix"],
                      "continuation":tok.decode(r["generated_token_ids"]),
                      "grammar_ok":None,"complete":None,"context_appropriate":None,"natural":None})
    write_json(a.output_dir/f"blind_review_{a.epoch:02d}.json",blind)
    write_json(a.output_dir/f"blind_key_{a.epoch:02d}.json",mapping)
    print("Reports saved:",a.output_dir,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","train","compare"))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--epoch",type=int,default=1)
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--v078-checkpoint",type=Path,default=prior.V078_START)
    p.add_argument("--v0792-checkpoint",type=Path,default=prior.START)
    p.add_argument("--v0793-checkpoint",type=Path,default=verbs.START)
    p.add_argument("--v0794-checkpoint",type=Path,default=prev.START)
    p.add_argument("--start-checkpoint",type=Path,default=START)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.set_defaults(per_language=2500,author_cap=.15,mine_per_language=128)
    a=p.parse_args()
    if a.mode=="train" and not a.arm:
        p.error("train requires --arm")
    if not 1<=a.epochs<=3 or not 1<=a.epoch<=3:
        p.error("epochs and epoch must be 1..3")
    if a.resume and a.mode!="train":
        p.error("--resume requires train")
    prepared=prepare(a)
    if a.mode=="prepare":
        info=prepared[-2]
        write_json(a.output_dir/"curricula.json",info)
        print(json.dumps({k:v for k,v in info.items() if k not in ("quads","fresh_dev","previous_dev")},ensure_ascii=False),flush=True)
    elif a.mode=="train":
        train(a,prepared)
    else:
        compare(a,prepared)

if __name__=="__main__":
    main()
