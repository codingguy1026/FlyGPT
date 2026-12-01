"""v0.7.9.3: matched natural sentence completeness/coherence curriculum.

A and B start from v0792 C. Common bilingual replay and article rehearsal.
A uses random authentic supplements, B uses conservative predicate/clause
cues, matched by language, word-length bin and article form. No runtime
filters, no automatic claim that heuristics certify grammar.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from papiti_lm.corpus import Example, RESERVED, UNK
from papiti_lm.grammar_curriculum import Pair
from papiti_lm.completion_curriculum import NEW_PREFIXES
from scripts.eval_papiti_robust import PREFIXES, trace
from scripts.train_papiti_foundation import PROMPTS, digest, key
from scripts.train_papiti_robust import corrupt_context
from scripts.train_papiti_v075 import ROOT, REFERENCE, write_json
from scripts.train_papiti_v075_warm import BATCH, NOISE, SEED, metrics
from scripts.train_papiti_grammar import pair_scores
from scripts.train_papiti_v077 import bank_digest, prefix_of
from scripts.train_papiti_v0792 import (
    OUT as V0792_OUT, VERSION as V0792_VERSION, START as V078_START,
    prepare as previous_prepare, article_hits,
)
from scripts.audit_papiti_v075 import rollout_audit
from scripts.audit_papiti_v0791 import describe_record, summarize, pair_details

OUT = Path("artifacts/papiti_v0793_complete")
START = V0792_OUT / "articles_ul" / "epoch_01.pt"
VERSION = "v0.7.9.3-completeness"
ARMS = ("control", "completion")
LR = .00005
REPLAY = 1536
SUPPLEMENT = 256

# Original development examples, never training targets. The contrasts
# target missing finite predicates, agreement with a plausible situation,
# and sentence closure. Some alternatives can be plausible in unusual
# contexts; this is a narrow preference diagnostic, not a semantic oracle.
DEV = (
    Pair("en","completion","The mechanic tightened the loose bolt.","The mechanic the loose bolt."),
    Pair("en","completion","Our neighbor feeds the stray puppy.","Our neighbor the stray puppy."),
    Pair("en","completion","The glass jar contains dried beans.","The glass jar dried beans."),
    Pair("en","completion","Several hikers reached the summit.","Several hikers the summit."),
    Pair("en","completion","The baker was kneading the dough.","The baker kneading the dough."),
    Pair("en","completion","A distant bell rang twice.","A distant bell twice."),
    Pair("en","coherence","The swimmer dried her hair with a towel.","The swimmer dried her hair with a fork."),
    Pair("en","coherence","The librarian returned the novel to its shelf.","The librarian returned the novel to its engine."),
    Pair("en","coherence","The thirsty runner drank some water.","The thirsty runner drank some paper."),
    Pair("en","coherence","The frozen pond melted in the warm sun.","The frozen pond melted in the cold freezer."),
    Pair("en","coherence","The pianist played the melody on a piano.","The pianist played the melody on a spoon."),
    Pair("en","coherence","The lost traveler unfolded the map.","The lost traveler unfolded the soup."),
    Pair("ko","completion","정비사가 느슨한 나사를 조였다.","정비사가 느슨한 나사를."),
    Pair("ko","completion","마을 주민들이 오래된 다리를 고쳤다.","마을 주민들이 오래된 다리를."),
    Pair("ko","completion","서랍 속에 낡은 열쇠가 있었다.","서랍 속에 낡은 열쇠가."),
    Pair("ko","completion","요리사가 반죽을 천천히 섞었다.","요리사가 반죽을 천천히."),
    Pair("ko","completion","우체부가 골목을 지나갔다.","우체부가 골목을."),
    Pair("ko","completion","멀리서 기차 소리가 들렸다.","멀리서 기차 소리가."),
    Pair("ko","coherence","목이 마른 등산객은 물을 마셨다.","목이 마른 등산객은 돌을 마셨다."),
    Pair("ko","coherence","어두운 지하실에서 손전등을 켰다.","어두운 지하실에서 수저를 켰다."),
    Pair("ko","coherence","젖은 머리를 수건으로 닦았다.","젖은 머리를 연필로 닦았다."),
    Pair("ko","coherence","눈이 쌓인 길에서 조심스럽게 걸었다.","눈이 쌓인 길에서 조심스럽게 녹았다."),
    Pair("ko","coherence","농부가 밭에 씨앗을 심었다.","농부가 밭에 구름을 심었다."),
    Pair("ko","coherence","재봉사가 천을 가위로 잘랐다.","재봉사가 천을 바람으로 잘랐다."),
)
FRESH = {
    "en": ("The tired gardener ", "After the curtain opened, ",
           "The noisy engine ", "If the milk spills, ",
           "The musician near the stage ", "Before the ferry departed, "),
    "ko": ("낡은 우산이 ", "수업이 시작되자 ", "빵을 구운 뒤 ",
           "길을 잃으면 ", "시장에 도착했을 때 ", "화분 옆에 "),
}
EN_FINITE = re.compile(r"\b(?:am|is|are|was|were|has|have|had|does|do|did|can|could|will|would|should|must|went|came|saw|made|took|gave|got|found|knew|thought|left|felt|bought|brought|kept|stood|sat|ran|ate|drank|wrote|read|said|told|began|met|heard|slept|spoke|became|[a-z]{3,}ed)\b", re.I)
EN_CONNECT = re.compile(r"\b(?:because|although|when|while|after|before|if|since|until|so that)\b", re.I)
KO_END = re.compile(r"(?:했다|한다|있다|없다|된다|이었다|였다|었다|았다|겠다|였다|이다|습니다|어요|아요|해요|세요|네요|군요|구나|했다|었다|았다|는다|ㄴ다|다|죠|지요)[.!?]$")
KO_CONNECT = re.compile(r"(?:해서|어서|아서|워서|여서|와서|라서|지만|면서|다가|더니|으니까|니까|으면|면|자마자|고 나서|기 전에|은 뒤|는 동안)(?:\s|,)")
EN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def words(lang, text):
    return EN_WORD.findall(text.lower()) if lang == "en" else text.split()

def cue(lang, text):
    if lang == "en":
        finite = bool(EN_FINITE.search(text))
        linked = finite and bool(EN_CONNECT.search(text))
    else:
        finite = bool(KO_END.search(text))
        linked = finite and bool(KO_CONNECT.search(text))
    return int(finite) + int(linked)

def stratum(lang, text):
    n = len(words(lang,text))
    # Match approximate lengths and a/an presence to protect article rehearsal.
    form = tuple(sorted({a for a,_ in article_hits(text)})) if lang == "en" else ()
    return (min(n//3, 6), form)

def choose_matched(pool, lang, count, seed):
    """Same stratum counts, equal rows; control may also contain good sentences."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in sorted(pool, key=lambda r: (str(r["id"]), key(r["text"]))):
        by[stratum(lang,r["text"])].append(r)
    ranked = [r for group in by.values() for r in group if cue(lang,r["text"]) > 0]
    rng.shuffle(ranked)
    ranked.sort(key=lambda r: cue(lang,r["text"]), reverse=True)
    # Cap identical first two-word stems to reduce repeated constructions.
    picked = []
    stems = Counter()
    for r in ranked:
        stem = key(prefix_of(r["text"]))
        if stems[stem] >= 3:
            continue
        picked.append(r)
        stems[stem] += 1
        if len(picked) == count:
            break
    if len(picked) != count:
        raise ValueError(f"insufficient cue-selected {lang} rows: {len(picked)}/{count}")
    quotas = Counter(stratum(lang,r["text"]) for r in picked)
    control = []
    for k,n in sorted(quotas.items()):
        control.extend(rng.sample(by[k],n))
    rng.shuffle(control)
    rng.shuffle(picked)
    return control,picked

def prepare(a):
    from papiti_lm.model import load_checkpoint
    old_args = argparse.Namespace(**vars(a))
    old_args.start_checkpoint = a.v078_checkpoint
    old_args.refresh_steps = 50
    old_args.mine_per_refresh = 64
    ref,tok,_,groups,dev,known,arm_seq,_,rows,old_sig,info = previous_prepare(old_args)
    model,ct,meta = load_checkpoint(a.start_checkpoint)
    if (meta.get("version"),meta.get("arm"),meta.get("epoch")) != (V0792_VERSION,"articles_ul",1):
        raise ValueError("expected v0792 C epoch 1")
    if meta.get("signature") != dict(old_sig,arm="articles_ul"):
        raise ValueError("v0792 checkpoint signature mismatch")
    if (ct.characters,ct.merges) != (tok.characters,tok.merges) or model.config != ref.config:
        raise ValueError("tokenizer/model mismatch")
    previous = arm_seq["articles_ul"]
    article_replay = previous[-len(info["curricula"]["articles_ul"]):]
    base = previous[:-len(article_replay)]
    replay = []
    for i,lang in enumerate(PROMPTS):
        prefix = tok.prompt(PROMPTS[lang])
        subset = [(x,y) for x,y in base if x[:len(prefix)] == prefix]
        replay.extend(random.Random(793100+i).sample(subset,REPLAY))
    # No exact development/validation sentences or diagnostic prefixes in supplements.
    train_keys = {key(r["text"]) for r in rows["train"]}
    held = {key(r["text"]) for split in ("valid","old_valid") for r in rows[split]}
    held.update(key(t) for p in dev for t in (p.good,p.bad))
    prior_keys = {key(tok.decode([t for t in y if t >= RESERVED])) for _,y in previous}
    all_pairs = [p for p in DEV if not ({key(p.good),key(p.bad)} & (train_keys|held|prior_keys|known))
                 and all(UNK not in tok.encode(t) and
                         len(tok.prompt(PROMPTS[p.lang]))+len(tok.encode(t)) <= model.config.context
                         for t in (p.good,p.bad))]
    if len(all_pairs) < 16:
        raise ValueError("new diagnostic coverage insufficient")
    held.update(key(t) for p in DEV for t in (p.good,p.bad))
    excluded = {l:{key(prefix_of(t)) for p in (*dev,*DEV) if p.lang == l for t in (p.good,p.bad)}
                | {key(prefix_of(r["text"])) for split in ("valid","old_valid")
                   for r in rows[split] if r["lang"] == l}
                | {key(prefix_of(p)) for p in (*PREFIXES[l],*NEW_PREFIXES[l],*FRESH[l])}
                for l in PROMPTS}
    # Exclude exact known prior C material; older corpus exposure is possible.
    blocked_keys = held | prior_keys
    supplements = {arm:[] for arm in ARMS}
    sizes = {}
    for i,lang in enumerate(PROMPTS):
        pool = []
        for r in rows["train"]:
            if r["lang"] != lang:
                continue
            text = r["text"].strip()
            n = len(words(lang,text))
            if not 5 <= n <= 24 or not text.endswith((".", "!", "?")):
                continue
            if key(text) in blocked_keys or key(prefix_of(text)) in excluded[lang]:
                continue
            if re.search(r"\b(?:Tom|Mary)\b",text,re.I) or (lang=="ko" and ("톰" in text or "메리" in text)):
                continue
            if UNK in tok.encode(text) or len(tok.prompt(PROMPTS[lang]))+len(tok.encode(text)) > model.config.context:
                continue
            pool.append(r)
        control,target = choose_matched(pool,lang,SUPPLEMENT,793200+i)
        sizes[lang] = {"pool":len(pool),"cue_positive":sum(cue(lang,r["text"])>0 for r in pool)}
        for arm,chosen in zip(ARMS,(control,target)):
            supplements[arm].extend({"lang":lang,"id":str(r["id"]),"text":r["text"],
                                     "cue":cue(lang,r["text"])} for r in chosen)
    seqs = {arm:replay+article_replay+[tok.sequence(Example("completion-supplement",PROMPTS[r["lang"]],r["text"]),
                    model.config.context) for r in supp] for arm,supp in supplements.items()}
    sig = {"version":VERSION,"parent":old_sig,"start_sha256":digest(a.start_checkpoint),
           "script_sha256":digest(Path(__file__)),"seed":SEED,"batch":BATCH,"lr":LR,
           "noise_rate":NOISE,"replay_per_language":REPLAY,"supplement_per_language":SUPPLEMENT,
           "article_replay":len(article_replay),
           "selection_sha256":{arm:bank_digest(v) for arm,v in supplements.items()},
           "new_dev_sha256":bank_digest([[p.lang,p.family,p.good,p.bad] for p in all_pairs])}
    report = {"pool_sizes":sizes,"supplements":supplements,
              "cue_counts":{arm:{lang:dict(Counter(r["cue"] for r in supp if r["lang"]==lang))
                                for lang in PROMPTS} for arm,supp in supplements.items()},
              "target_tokens":{arm:sum(sum(t!=-100 for t in y) for _,y in v) for arm,v in seqs.items()},
              "new_dev_counts":dict(Counter(p.lang+"/"+p.family for p in all_pairs)),
              "limitations":"Cues are heuristic, not parsed grammar or human review. Same rows/steps and approximate length/article strata, not exact token budgets. Old train material may have been seen in earlier versions. Exact and prefix quarantine only; semantic disjointness not proven. Sealed test not read."}
    return model,tok,meta,groups,dev,all_pairs,known|prior_keys,rows,seqs,sig,report

def train(a,p):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint
    model,tok,meta,groups,dev,new_dev,known,rows,seqs,sig,info=p
    seq = seqs[a.arm]
    sig = dict(sig,arm=a.arm)
    out=a.output_dir/a.arm
    out.mkdir(parents=True,exist_ok=True)
    if (out/"epoch_01.pt").exists() or (out/"latest.pt").exists():
        raise ValueError("existing run; choose another output directory")
    torch.manual_seed(SEED)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    rng=random.Random(793301)
    noisy=[(corrupt_context(x,y,rng,NOISE)[0],y) for x,y in seq]
    loader=DataLoader(noisy,batch_size=BATCH,shuffle=True,collate_fn=_collate,
                      generator=torch.Generator().manual_seed(SEED+1))
    print(json.dumps({"arm":a.arm,"train_count":len(seq),"steps":len(loader),
                      "signature":sig,"cue_counts":info["cue_counts"]}),flush=True)
    model.train()
    total=count=0
    for step,(x,y) in enumerate(loader,1):
        opt.zero_grad(set_to_none=True)
        loss=model.loss(x,y)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        n=int(y.ne(-100).sum())
        total+=float(loss.detach())*n
        count+=n
        if step%50==0:
            print(json.dumps({"arm":a.arm,"step":step,"steps":len(loader),"train_nll":total/count}),flush=True)
    result={**metrics(model,tok,groups,dev),"new_diagnostics":pair_scores(model,tok,new_dev),
            "arm":a.arm,"train_nll":total/count,"steps":len(loader)}
    print(json.dumps(result,ensure_ascii=False),flush=True)
    save_checkpoint(out/"epoch_01.pt",model,tok,dict(meta,version=VERSION,arm=a.arm,epoch=1,signature=sig))
    write_json(out/"metrics_01.json",result)
    write_json(out/"curriculum.json",info["supplements"][a.arm])
    print("Training finished:",out,flush=True)

def record(model,tok,lang,prefix,temp,seed,known):
    return describe_record(dict(trace(model,tok,PROMPTS[lang],prefix,temp,seed),
                lang=lang,prefix=prefix,temperature=temp,seed=seed,
                exact_training_match=False))

def generation(model,tok,known,prefixes,settings):
    result=[]
    for lang,pp in prefixes.items():
        for temp,seed in settings:
            for prefix in pp:
                if UNK in tok.encode(prefix):
                    continue
                r=record(model,tok,lang,prefix,temp,seed,known)
                r["exact_training_match"]=key(r["output"]) in known
                result.append(r)
    return result

def summarize_groups(records):
    return {f"{l}/{t}":dict(summarize([r for r in records if r["lang"]==l and r["temperature"]==t]),
            exact_training_matches=sum(r["exact_training_match"] for r in records if r["lang"]==l and r["temperature"]==t))
            for l in PROMPTS for t in (0.,.8)}

def article_scores(model,tok,dev):
    out={a:{"n":0,"mean_wins":0,"sum_wins":0} for a in ("a","an")}
    for p in pair_details(model,tok,dev):
        if not p["family"].endswith("article"):
            continue
        g,b=article_hits(p["good"]),article_hits(p["bad"])
        if len(g)==len(b)==1 and g[0][0]!=b[0][0]:
            row=out[g[0][0]]
            row["n"]+=1
            row["mean_wins"]+=int(p["mean_win"])
            row["sum_wins"]+=int(p["sum_win"])
    return out

def compare(a,p):
    from papiti_lm.model import load_checkpoint
    model,tok,meta,groups,dev,new_dev,known,rows,seqs,sig,info=p
    models=[("reference",model)]
    for arm in ARMS:
        m,ct,md=load_checkpoint(a.output_dir/arm/"epoch_01.pt")
        if md.get("signature")!=dict(sig,arm=arm) or md.get("epoch")!=1 or (
               ct.characters,ct.merges)!=(tok.characters,tok.merges):
            raise ValueError("checkpoint mismatch "+arm)
        models.append((arm,m))
    rng=random.Random(76091)
    samples={}
    for lang in PROMPTS:
        group=[r for r in rows["valid"] if r["lang"]==lang and UNK not in tok.encode(r["text"])]
        samples[lang]=rng.sample(group,min(64,len(group)))
    fixed={l:list(dict.fromkeys((*PREFIXES[l],*NEW_PREFIXES[l]))) for l in PROMPTS}
    results=[]
    review=[]
    for name,m in models:
        mk=known|{key(r["text"]) for r in info["supplements"].get(name,[])}
        rec=generation(m,tok,mk,fixed,((0.,42),(.8,2026)))
        extra=generation(m,tok,mk,FRESH,((0.,42),(.8,79301),(.8,79302)))
        result={"model":name,**metrics(m,tok,groups,dev),
                "new_diagnostics":pair_scores(m,tok,new_dev),
                "article_by_correct_form":article_scores(m,tok,dev),
                "generation":summarize_groups(rec),
                "fresh_generation":summarize_groups(extra),
                "validation_rollouts":{l:rollout_audit(m,tok,samples[l],24) for l in PROMPTS}}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        results.append(dict(result,records=rec,fresh_records=extra))
        review.extend((name,r) for r in rec+extra)
    write_json(a.output_dir/"compare_epoch_01.json",{"results":results,"signature":sig,
              "curriculum":info,"sealed_test_read":False,
              "new_dev_pairs":[[p.lang,p.family,p.good,p.bad] for p in new_dev],
              "limitations":"Fresh authored dev prompts, not an independent sealed test. Mean/sum pair scores are length-sensitive; inspect blind generation for genuine quality. Single training seed; two sampling seeds on fresh prompts."})
    random.Random(79399).shuffle(review)
    blind=[]
    mapping={}
    for i,(name,r) in enumerate(review):
        ident=f"R{i:03d}"
        mapping[ident]={"model":name,"seed":r["seed"],"temperature":r["temperature"]}
        blind.append({"id":ident,"lang":r["lang"],"prefix":r["prefix"],"output":r["output"],
                      "grammar_ok":None,"complete":None,"coherent":None,"natural":None})
    write_json(a.output_dir/"blind_review_01.json",blind)
    write_json(a.output_dir/"blind_key_01.json",mapping)
    print("Reports saved:",a.output_dir,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","train","compare"))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--v078-checkpoint",type=Path,default=V078_START)
    p.add_argument("--start-checkpoint",type=Path,default=START)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.set_defaults(per_language=2500,author_cap=.15,mine_per_language=128)
    a=p.parse_args()
    if a.mode=="train" and not a.arm:
        p.error("train requires --arm")
    prepared=prepare(a)
    if a.mode=="prepare":
        info=prepared[-1]
        write_json(a.output_dir/"curricula.json",info)
        print(json.dumps({k:v for k,v in info.items() if k!="supplements"},ensure_ascii=False),flush=True)
        print("Train counts:",{arm:len(v) for arm,v in prepared[-3].items()},flush=True)
    elif a.mode=="train":
        train(a,prepared)
    else:
        compare(a,prepared)

if __name__=="__main__":
    main()
