"""v0.8.2 correction: matched A/B/C, with a fixed training-only error bank.
A: positive CE + retention. B: A + local contrast/anchor CE.
C: B + conservative generated error unlikelihood and reviewed pair ranking.
No generation-time changes. Mining source: v081 context epoch 3.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from papiti_lm.corpus import RESERVED, UNK, EOS
from scripts.train_papiti_v077 import loop_hits, unlikelihood
from scripts.eval_papiti_robust import trace
from papiti_lm import context_curriculum_v082 as bank
from scripts import train_papiti_v081 as v081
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

VERSION = "v0.8.2-generation-correction"
OUT = Path("artifacts/papiti_v082_correction")
START = prev.OUT/"context"/"epoch_01.pt"
ARMS = ("control","context","correction")
ERROR_WEIGHT = .20
REVIEW_WEIGHT = .35
MINING_QUADS = 40
ERROR_BATCH = 4
MINING_LIMIT = 64
LR = .00003
QUADS_PER_LANG = 250
OLD_QUADS_PER_LANG = 100
PRIOR_EPOCH3 = v081.OUT/"context"/"epoch_03.pt"
SAVE_EVERY = 25
AUX_INTERVAL = 2
AUX_BATCH = 4
KL_WEIGHT = .30
RANK_WEIGHT = 1.0
ANCHOR_WEIGHT = .35
LOCAL_WEIGHT = .50
LOCAL_WINDOW = 8
ANCHOR_MIN = 12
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
    model,teacher,tok,meta,groups,dev,new_dev,known,rows,old_seq,_,old_sig,old_info,verbinfo=v081.prepare(a)
    replay_count=old_info["replay_count"]
    old_count=old_info["old_context_count"]
    base=old_seq[:replay_count+old_count]
    held={key(r["text"]) for split in ("valid","old_valid") for r in rows[split]}
    held.update(key(t) for p in (*dev,*new_dev,*prior.DEV) for t in (p.good,p.bad))
    held.update(key(r["text"]) for r in verbinfo["holdout"])
    held.update(key(t) for l in PROMPTS for t in (*prior.PREFIXES[l],*prior.NEW_PREFIXES[l],*prior.FRESH[l]))
    for table in (prev.DEV,v081.bank.DEV,bank.DEV):
        for pairs in table.values():
            for c1,t1,c2,t2 in pairs:
                held.update(key(t) for t in (c1,t1,c2,t2))
                held.update(key(c+" "+t) for c in (c1,c2) for t in (t1,t2))
    limit=model.config.context
    inherited={}
    selected={}
    pool_sizes={}
    for i,l in enumerate(PROMPTS):
        inherited[l]=choose_balanced([r for r in old_info["quads"] if r["lang"]==l
                                     and valid_quad(tok,r,held,limit)],OLD_QUADS_PER_LANG,820010+i)
        pool=[r for r in bank.candidates(l) if valid_quad(tok,r,held,limit)
              and not any(key(c+" "+t) in known for c,t in zip(r["contexts"],r["targets"]))]
        pool_sizes[l]=len(pool)
        selected[l]=choose_balanced(pool,QUADS_PER_LANG,820100+i)
    n=min(map(len,selected.values()))
    old_n=min(map(len,inherited.values()))
    if n<100 or old_n<50:
        raise ValueError("insufficient encodable training families: "+str(pool_sizes))
    quads=[r for l in PROMPTS for r in inherited[l][:old_n]+selected[l][:n]]
    positives=[prev.continuation(tok,r["lang"],c,t,limit)
               for r in quads for c,t in zip(r["contexts"],r["targets"])]
    ranks=[[prev.continuation(tok,r["lang"],c,t,limit)
            for c in r["contexts"] for t in r["targets"]] for r in quads]
    components={key(t) for r in quads for t in r["contexts"]+r["targets"]}
    historical_components={key(t) for r in old_info["quads"] for t in r["contexts"]+r["targets"]}
    full={key(c+" "+t) for r in quads for c,t in zip(r["contexts"],r["targets"])}
    ground=[]
    for l in PROMPTS:
        for c1,t1,c2,t2 in bank.DEV[l]:
            r={"lang":l,"contexts":[c1,c2],"targets":[t1,t2]}
            if valid_quad(tok,r,known|historical_components|components|full,limit):
                ground.append(r)
    counts=Counter(r["lang"] for r in ground)
    if min(counts.get(l,0) for l in PROMPTS)<2:
        raise ValueError("insufficient new encodable dev pairs: "+str(counts))
    seq=base+positives
    sig={"version":VERSION,"v081_signature":old_sig,"start_sha256":digest(a.start_checkpoint),
         "script_sha256":digest(Path(__file__)),"curriculum_script_sha256":digest(Path(bank.__file__)),
         "seed":SEED,"batch":BATCH,"lr":LR,"noise":NOISE,"rank_interval":AUX_INTERVAL,
         "rank_batch":AUX_BATCH,"rank_weight":RANK_WEIGHT,"kl_weight":KL_WEIGHT,
         "anchor_weight":ANCHOR_WEIGHT,"local_weight":LOCAL_WEIGHT,"local_window":LOCAL_WINDOW,
         "anchor_min":ANCHOR_MIN,"margin":MARGIN,"replay_count":replay_count,"old_context_count":old_count,
         "train_count":len(seq),"quad_sha256":bank_digest(quads),"fresh_sha256":bank_digest(ground)}
    info={"quads":quads,"fresh_dev":old_info["fresh_dev"],"previous_dev":old_info["previous_dev"],
          "ground_dev":ground,"ground_dev_counts":dict(counts),"pool_sizes":pool_sizes,
          "new_quads_per_language":n,"inherited_quads_per_language":old_n,
          "new_styles":dict(Counter(r["style"] for l in PROMPTS for r in selected[l][:n])),
          "families":{l:len({r["family"] for r in selected[l][:n]}) for l in PROMPTS},
          "replay_count":replay_count,"old_context_count":old_count,"train_count":len(seq),
          "positive_examples":len(positives),"target_tokens":sum(sum(t!=-100 for t in y) for _,y in seq),
          "limitations":"Authored synthetic family variants; exact exclusions, not semantic disjointness. Same positives and KL in both arms; B combines two extra objectives; C adds error-bank losses and compute. Static bank from a prior model, not dynamically refreshed. One seed. Development not sealed test."}
    return model,teacher,tok,meta,groups,dev,new_dev,known|full,rows,seq,ranks,sig,info,verbinfo

def error_bank_path(a):
    return a.output_dir/"error_bank.json"

def mining_signature(a,p):
    return {"training":p[-3],"source_sha256":digest(a.prior_epoch3),
            "quads_per_language":MINING_QUADS,"max_tokens":MINING_LIMIT,
            "seed":82401,"policy":"strict-loop, empty, exact-swapped; optional reviewed full sequence"}

def mine_errors(a,p):
    """Generate from training contexts only. Never train on dev outputs."""
    from papiti_lm.model import load_checkpoint
    model,teacher,tok,meta,groups,dev,new_dev,known,rows,seq,ranks,sig,info,verbinfo=p
    if not a.prior_epoch3.exists():
        raise ValueError("v081 epoch3 checkpoint required for mining")
    source,ct,md=load_checkpoint(a.prior_epoch3)
    if md.get("signature")!=dict(sig["v081_signature"],arm="context") or md.get("epoch")!=3 or (ct.characters,ct.merges)!=(tok.characters,tok.merges):
        raise ValueError("v081 epoch3 mining source mismatch")
    signature=mining_signature(a,p)
    path=error_bank_path(a)
    if path.exists():
        existing=json.loads(path.read_text(encoding="utf-8"))
        if existing["signature"]!=signature:
            raise ValueError("existing error bank signature mismatch")
        print("Existing mining bank; no overwrite.",existing["counts"],flush=True)
        return
    source.eval()
    natural=set()
    for r in rows["train"]:
        natural.update(b for _,b in loop_hits(tok.encode(r["text"])))
    for _,y in seq:
        natural.update(b for _,b in loop_hits([t for t in y if t>=RESERVED]))
    for q in info["quads"]:
        for c,t in zip(q["contexts"],q["targets"]):
            natural.update(b for _,b in loop_hits(tok.encode(c+" "+t)))
    # Prepare() already excludes all held-out context and target strings.
    # Deduplicate exact training contexts, not merely complete pairs.
    held={key(t) for k in ("previous_dev","fresh_dev","ground_dev")
          for q in info[k] for t in q["contexts"]+q["targets"]}
    held.update(key(r["text"]) for s in ("valid","old_valid") for r in rows[s])
    held.update(key(t) for l in PROMPTS for t in (*prior.PREFIXES[l],*prior.NEW_PREFIXES[l],*prior.FRESH[l]))
    held.update(key(t) for q in (*dev,*new_dev,*prior.DEV) for t in (q.good,q.bad))
    held.update(key(r["text"]) for r in verbinfo["holdout"])
    held.update(key(c+" "+t) for table in ("previous_dev","fresh_dev","ground_dev")
                for q in info[table] for c in q["contexts"] for t in q["targets"])
    negatives=[]
    review=[]
    seen=set()
    used=set()
    counts=Counter()
    for i,l in enumerate(PROMPTS):
        qs=choose_balanced([q for q in info["quads"] if q["lang"]==l],MINING_QUADS,82401+i)
        prompt=tok.prompt(PROMPTS[l])
        for q in qs:
            for j,(c,gold) in enumerate(zip(q["contexts"],q["targets"])):
                if key(c) in held or key(c) in used:
                    continue
                used.add(key(c))
                prefix=c+" "
                before=prompt+tok.encode(prefix)
                g=tok.encode(gold)
                alt=tok.encode(q["targets"][1-j])
                rec=trace(source,tok,PROMPTS[l],prefix,0.,82401,max_tokens=MINING_LIMIT)
                ids=rec["generated_token_ids"]
                generated=tok.decode(ids)
                if ids and ({key(generated),key(c+" "+generated)} & held):
                    counts[l+"/held_output_excluded"]+=1
                    continue
                if ids==g and rec["eos"]:
                    counts[l+"/exact_gold"]+=1
                    continue
                ident=f"E{len(review):04d}"
                auto=[]
                def add(history,bad,kind):
                    if len(history)>model.config.context:
                        return
                    k=(tuple(history),bad)
                    if k in seen:
                        return
                    seen.add(k)
                    negatives.append({"lang":l,"context":history,"bad":bad,"kind":kind,"review_id":ident})
                    auto.append(kind)
                    counts[l+"/"+kind]+=1
                if not ids and rec["eos"]:
                    add(before,EOS,"empty")
                kept=0
                for pos,block in loop_hits(ids):
                    if block in natural or ids[:pos+1]==g[:pos+1]:
                        continue
                    add(before+ids[:pos],ids[pos],"strict_loop")
                    kept+=1
                    if kept>=2:
                        break
                # Only exact swapped training targets qualify automatically
                # for sequence ranking. Other semantic errors need review.
                pair_ok=bool(ids and rec["eos"] and ids!=g and
                             len(before)+len(ids)<=model.config.context and
                             not any(t<RESERVED for t in ids))
                swapped=pair_ok and ids==alt
                if swapped:
                    counts[l+"/exact_swapped"]+=1
                review.append({"id":ident,"lang":l,"context":c,"gold":gold,
                               "alternative":q["targets"][1-j],"output":tok.decode(ids),
                               "eos":rec["eos"],"generated_ids":ids,"pair_ok":pair_ok,
                               "auto_pair":swapped,"auto_tokens":auto,
                               "human_error_label":None})
            if len(review) and len(review)%20==0:
                print("Mining:",len(review),"candidates",flush=True)
    counts["review_candidates"]=len(review)
    counts["automatic_token_negatives"]=len(negatives)
    counts["automatic_pairs"]=sum(r["auto_pair"] for r in review)
    obj={"signature":signature,"negatives":negatives,"review":review,"counts":dict(counts)}
    write_json(path,obj)
    write_json(a.output_dir/"error_review.json",[{k:v for k,v in r.items() if k!="generated_ids"} for r in review])
    print(json.dumps(dict(counts),ensure_ascii=False),flush=True)
    for l in PROMPTS:
        print(l,"review examples:")
        for r in [v for v in review if v["lang"]==l and v["pair_ok"]][:5]:
            print(r["id"],r["context"],"=>",r["output"],"| expected e.g.",r["gold"])
    print("Bank saved:",path,flush=True)

def load_errors(a,p):
    model,teacher,tok,meta,groups,dev,new_dev,known,rows,seq,ranks,sig,info,verbinfo=p
    bank_path=error_bank_path(a)
    if not bank_path.exists():
        raise ValueError("run mine before train or compare")
    obj=json.loads(bank_path.read_text(encoding="utf-8"))
    if obj["signature"]!=mining_signature(a,p):
        raise ValueError("error bank signature mismatch")
    approved=[] if a.approved is None else json.loads(a.approved.read_text(encoding="utf-8"))
    if not isinstance(approved,list) or any(not isinstance(i,str) for i in approved):
        raise ValueError("approved JSON must be a list of reviewed error IDs")
    approved=set(approved)
    if not approved <= {r["id"] for r in obj["review"] if r["pair_ok"]}:
        raise ValueError("unknown or ineligible reviewed error ID")
    pairs=[]
    for r in obj["review"]:
        if not (r["auto_pair"] or r["id"] in approved):
            continue
        l,c=r["lang"],r["context"]
        prefix=tok.prompt(PROMPTS[l])+tok.encode(c+" ")
        def sequence(tokens):
            stream=prefix+tokens+[EOS]
            if len(stream)-1>model.config.context:
                raise ValueError("error sequence too long")
            y=stream[1:]
            y[:len(prefix)-1]=[-100]*(len(prefix)-1)
            return stream[:-1],y
        pairs.append((l,sequence(tok.encode(r["gold"])),sequence(r["generated_ids"])))
    a.error_tokens=obj["negatives"]
    a.error_pairs=pairs
    if not a.error_tokens and not a.error_pairs:
        raise ValueError("no confirmed automatic or reviewed errors; inspect error_review.json")
    sig=dict(sig,error_bank_sha256=bank_digest(obj),approved_sha256=bank_digest(sorted(approved)),
             error_weight=ERROR_WEIGHT,review_weight=REVIEW_WEIGHT,error_batch=ERROR_BATCH)
    info=dict(info,error_counts=obj["counts"],approved_count=len(approved),
              error_tokens=len(a.error_tokens),error_pairs=len(pairs))
    return (*p[:-3],sig,info,verbinfo)

def balanced_errors(pool,rng):
    if not pool:
        return []
    groups={l:[r for r in pool if (r["lang"] if isinstance(r,dict) else r[0])==l] for l in PROMPTS}
    selected=[]
    remaining=[]
    for l,v in groups.items():
        rng.shuffle(v)
        n=min(len(v),ERROR_BATCH//2)
        selected.extend(v[:n])
        remaining.extend(v[n:])
    rng.shuffle(remaining)
    selected.extend(remaining[:ERROR_BATCH-len(selected)])
    return selected

def reviewed_rank(model,pairs):
    import torch.nn.functional as F
    from papiti_lm.cli import _collate
    x,y=_collate([s for _,good,bad in pairs for s in (good,bad)])
    mask=y.ne(-100)
    lp=model(x).log_softmax(-1).gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
    scores=(lp.masked_fill(~mask,0).sum(-1)/mask.sum(-1)).reshape(-1,2)
    return F.softplus(MARGIN-scores[:,0]+scores[:,1]).mean()

def compact(result):
    out={"model":result.get("model",result.get("arm")),"epoch":result.get("epoch"),
         "nll":result["validation"]["valid"]["macro_char_nll"],
         "grammar":{l:result["grammar_diagnostics"][l]["mean_wins"] for l in PROMPTS},
         "context":{k:{l:{i:result[k][l][i] for i in ("n","paired_wins","choice_wins","mean_paired_margin")}
                       for l in PROMPTS} for k in ("fresh_context_probe","ground_context_probe")}}
    if "train_nll" in result:
        out.update({k:result[k] for k in ("train_nll","kl_mean","rank_mean","ul_mean","review_mean","ul_steps","review_steps")})
    if "ground_context_generation" in result:
        for k in ("generation","previous_context_generation","fresh_context_generation","ground_context_generation"):
            g=result[k]
            out[k]={"n":sum(v["n"] for v in g.values()),"eos":sum(v["eos"] for v in g.values()),
                    "empty":sum(v["empty_continuations"] for v in g.values()),
                    "repeat_trigrams":sum(v["repeat_trigrams"] for v in g.values()),
                    "strict":sum(v["strict_loop_cases"] for v in g.values())}
        out["validation_repeat_trigrams"]=sum(v["repeat_trigrams"] for l in result["validation_rollouts"].values() for v in l.values())
    return out

def batch_order(n,epoch):
    ids=list(range(n))
    random.Random(811000+epoch).shuffle(ids)
    return [ids[i:i+BATCH] for i in range(0,n,BATCH)]

def common_prefix(a,b):
    n=0
    for x,y in zip(a,b):
        if x!=y:
            break
        n+=1
    if n>=min(len(a),len(b)):
        raise ValueError("contrast targets must differ before ending")
    return n

def local_masks(y):
    """Four rows in c1/t1,c1/t2,c2/t1,c2/t2 order; only target positions."""
    import torch
    if y.ndim!=2 or y.shape[0]%4:
        raise ValueError("expected complete quadruples")
    loc=torch.zeros_like(y,dtype=torch.bool)
    anchor=torch.zeros_like(y,dtype=torch.bool)
    for i in range(0,len(y),4):
        positions=[y[j].ne(-100).nonzero(as_tuple=True)[0] for j in range(i,i+4)]
        ts=[y[j,p].tolist() for j,p in zip(range(i,i+4),positions)]
        if ts[0]!=ts[2] or ts[1]!=ts[3]:
            raise ValueError("unmatched contrast tokens")
        offset=common_prefix(ts[0],ts[1])
        for k,p in enumerate(positions):
            loc[i+k,p[offset:offset+LOCAL_WINDOW]]=True
            if k in (0,3):
                anchor[i+k,p[:max(ANCHOR_MIN,offset+LOCAL_WINDOW)]]=True
    return loc,anchor

def local_rank_from_scores(scores,margin=MARGIN):
    import torch.nn.functional as F
    a,b,c,d=scores.unbind(-1)
    # Within-context preference plus same-target cross-context preference.
    # The latter cannot be won by preferring one target regardless of input.
    return (F.softplus(margin-a+b)+F.softplus(margin-d+c)
           +F.softplus(margin-a+c)+F.softplus(margin-d+b)).mean()/4

def rank_loss(model,rank_seqs,ids):
    from papiti_lm.cli import _collate
    x,y=_collate([s for i in ids for s in rank_seqs[i]])
    mask=y.ne(-100)
    lp=model(x).log_softmax(-1).gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
    loc,anchor=local_masks(y)
    scores=lp.masked_fill(~loc,0).sum(-1)/loc.sum(-1)
    local=local_rank_from_scores(scores.reshape(-1,4))
    positive=-lp[anchor].mean()
    return LOCAL_WEIGHT*local+ANCHOR_WEIGHT*positive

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
    return {"ce_sum":0.,"tokens":0,"kl_sum":0.,"kl_steps":0,"rank_sum":0.,"rank_steps":0,
            "ul_sum":0.,"ul_steps":0,"review_sum":0.,"review_steps":0}

def evaluate(model,tok,groups,dev,new_dev,info,verbinfo):
    return {**metrics(model,tok,groups,dev),"new_diagnostics":pair_scores(model,tok,new_dev),
            "article_by_correct_form":prior.article_scores(model,tok,dev),
            "predicate_probe":verbs.probe(model,tok,verbinfo["holdout"]),
            "previous_context_probe":prev.context_probe(model,tok,info["previous_dev"]),
            "fresh_context_probe":prev.context_probe(model,tok,info["fresh_dev"]),
            "ground_context_probe":prev.context_probe(model,tok,info["ground_dev"])}

def train(a,p):
    import torch
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint,load_checkpoint
    model,teacher,tok,meta,groups,dev,new_dev,known,rows,seq,ranks,sig,info,verbinfo=p
    entropy_weight = getattr(a, "entropy_weight", None)
    sig=dict(sig,arm=a.arm)
    if entropy_weight is not None:
        sig=dict(sig, entropy_weight=entropy_weight)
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
                      "train_count":len(seq),"error_tokens":len(a.error_tokens),"error_pairs":len(a.error_pairs)},ensure_ascii=False),flush=True)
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
            if entropy_weight is not None and entropy_weight > 0:
                import torch.nn.functional as F
                from papiti_lm.math_loss import entropy_loss
                logits = model(x)
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                     y.reshape(-1), ignore_index=-100)
                ent = entropy_loss(logits, y.ne(-100))
                loss = ce + entropy_weight * ent
                totals["entropy_sum"] = totals.get("entropy_sum", 0.) - float(ent.detach())
                totals["entropy_steps"] = totals.get("entropy_steps", 0) + 1
            else:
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
                    if a.arm in ("context","correction"):
                        rank=rank_loss(model,ranks,rank_ids)
                        loss=loss+RANK_WEIGHT*rank
                        totals["rank_sum"]+=float(rank.detach())
                        totals["rank_steps"]+=1
                    if a.arm=="correction":
                        erng=random.Random(825000+epoch*100000+step)
                        token_batch=balanced_errors(a.error_tokens,erng)
                        pair_batch=balanced_errors(a.error_pairs,erng)
                        if token_batch:
                            ul=unlikelihood(model,token_batch)
                            loss=loss+ERROR_WEIGHT*ul
                            totals["ul_sum"]+=float(ul.detach())
                            totals["ul_steps"]+=1
                        if pair_batch:
                            pr=reviewed_rank(model,pair_batch)
                            loss=loss+REVIEW_WEIGHT*pr
                            totals["review_sum"]+=float(pr.detach())
                            totals["review_steps"]+=1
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
                "ul_mean":totals["ul_sum"]/max(1,totals["ul_steps"]),
                "review_mean":totals["review_sum"]/max(1,totals["review_steps"]),
                "ul_steps":totals["ul_steps"],"review_steps":totals["review_steps"],"steps":len(order)}
        if entropy_weight is not None:
            result["entropy_weight"] = entropy_weight
            result["predictive_entropy_mean"] = (totals["entropy_sum"]/totals["entropy_steps"]
                if totals.get("entropy_steps") else None)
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
        print(json.dumps(compact(result),ensure_ascii=False),flush=True)
        epoch+=1
        cursor=0
        totals=empty_totals()
        atomic_state(torch,latest,state_payload(model,opt,sig,epoch,cursor,totals))
    print("Training finished:",out,flush=True)

def compare(a,p):
    from papiti_lm.model import load_checkpoint
    model,teacher,tok,meta,groups,dev,new_dev,known,rows,seq,ranks,sig,info,verbinfo=p
    models=[("reference",model),("foundation_teacher",teacher)]
    if a.prior_epoch3.exists():
        old,ot,om=load_checkpoint(a.prior_epoch3)
        if om.get("signature")!=dict(sig["v081_signature"],arm="context") or om.get("epoch")!=3 or (ot.characters,ot.merges)!=(tok.characters,tok.merges):
            raise ValueError("v081 epoch3 checkpoint mismatch")
        models.append(("v081_epoch3",old))
    else:
        print("Prior epoch3 absent; comparing v080 and teacher only",flush=True)
    for arm in ARMS:
        m,ct,md=load_checkpoint(a.output_dir/arm/f"epoch_{a.epoch:02d}.pt")
        if md.get("signature")!=dict(sig,arm=arm) or md.get("epoch")!=a.epoch or (ct.characters,ct.merges)!=(tok.characters,tok.merges):
            raise ValueError("checkpoint mismatch "+arm)
        models.append((arm,m))
    fixed={l:list(dict.fromkeys((*prior.PREFIXES[l],*prior.NEW_PREFIXES[l]))) for l in PROMPTS}
    fresh={l:[c+" " for r in info["fresh_dev"] if r["lang"]==l for c in r["contexts"]] for l in PROMPTS}
    old={l:[c+" " for r in info["previous_dev"] if r["lang"]==l for c in r["contexts"]] for l in PROMPTS}
    ground={l:[c+" " for r in info["ground_dev"] if r["lang"]==l for c in r["contexts"]] for l in PROMPTS}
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
        groundrec=prior.generation(m,tok,known,ground,((0.,42),(.8,82001),(.8,82002)))
        result={"model":name,**evaluate(m,tok,groups,dev,new_dev,info,verbinfo),
                "generation":prior.summarize_groups(rec),
                "previous_context_generation":prior.summarize_groups(oldrec),
                "fresh_context_generation":prior.summarize_groups(freshrec),
                "ground_context_generation":prior.summarize_groups(groundrec),
                "validation_rollouts":{l:rollout_audit(m,tok,samples[l],24) for l in PROMPTS}}
        print(json.dumps(compact(result),ensure_ascii=False),flush=True)
        results.append(dict(result,records=rec,previous_context_records=oldrec,fresh_context_records=freshrec,ground_context_records=groundrec))
        review.extend((name,r) for r in oldrec+freshrec+groundrec)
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
    import torch
    torch.set_num_threads(min(4,torch.get_num_threads()))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","mine","train","compare"))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--epoch",type=int,default=1)
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--v078-checkpoint",type=Path,default=prior.V078_START)
    p.add_argument("--v0792-checkpoint",type=Path,default=prior.START)
    p.add_argument("--v0793-checkpoint",type=Path,default=verbs.START)
    p.add_argument("--v0794-checkpoint",type=Path,default=prev.START)
    p.add_argument("--start-checkpoint",type=Path,default=START)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--prior-epoch3",type=Path,default=PRIOR_EPOCH3)
    p.add_argument("--approved",type=Path,default=None,help="JSON list of manually confirmed training error IDs")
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
        print(json.dumps({k:v for k,v in info.items() if k not in ("quads","fresh_dev","previous_dev","ground_dev")},ensure_ascii=False),flush=True)
    elif a.mode=="mine":
        mine_errors(a,prepared)
    elif a.mode=="train":
        train(a,load_errors(a,prepared))
    else:
        compare(a,load_errors(a,prepared))

if __name__=="__main__":
    main()
