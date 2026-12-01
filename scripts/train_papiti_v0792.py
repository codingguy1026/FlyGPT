"""v0.7.9.2: matched article curriculum and additional repeat UL.

All arms start from v078 UL. A=control curriculum, B=balanced a/an,
C=identical B curriculum plus dynamic English repetition UL.
Never train on diagnostic or validation sentences; no runtime filters.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from papiti_lm.corpus import Example, RESERVED, UNK
from papiti_lm.completion_curriculum import NEW_PREFIXES
from scripts.audit_papiti_v075 import rollout_audit
from scripts.eval_papiti_robust import PREFIXES, trace
from scripts.train_papiti_foundation import PROMPTS, atomic_state, digest, key
from scripts.train_papiti_robust import corrupt_context
from scripts.train_papiti_v075 import ROOT, REFERENCE, write_json
from scripts.train_papiti_v075_warm import BATCH, NOISE, SEED, metrics
from scripts.train_papiti_v077 import (
    AUX_BATCH, INTERVAL, WEIGHT,
    bank_digest, loop_hits, prefix_of, prepare as prepare_v077, unlikelihood,
)

from scripts.train_papiti_v079 import START, MODES, prepare as base_prepare
from scripts.audit_papiti_v0791 import pair_details

OUT = Path("artifacts/papiti_v0792_articles")
VERSION = "v0.7.9.2-article-repeat"
LR = .00005
ARMS = ("control", "articles", "articles_ul")
REPLAY_PER_LANGUAGE = 2048
ARTICLE = re.compile(r"\b(a|an)\s+([A-Za-z]+)", re.I)

# Original, pronunciation-labelled material. These are training examples,
# not an evaluation answer table or inference-time pronunciation rule.
NOUNS = {
    "a": ("guitar", "pencil", "camera", "suitcase", "lantern", "helmet",
          "blanket", "telescope", "notebook", "drum", "kettle", "scarf",
          "flowerpot", "glove", "toy train", "map", "ticket", "painting",
          "wooden spoon", "silver ring", "tiny bell", "paper kite",
          "unicorn", "unicycle", "useful compass", "unique sculpture",
          "yellow notebook", "one-eyed pirate", "violin case", "radio",
          "green bottle", "digital watch", "model ship", "chessboard",
          "comic book", "basket", "pocket mirror", "raincoat", "crown",
          "snowman"),
    "an": ("igloo", "envelope", "acorn", "ostrich", "octopus", "ant",
           "easel", "ink bottle", "atlas", "island", "orchid", "eagle",
           "elephant", "arrow", "anchor", "apricot", "oyster", "opossum",
           "accordion", "engine", "airship", "emerald", "amulet",
           "ivory tower", "iron gate", "empty box", "electric guitar",
           "enormous balloon", "ancient statue", "unusual clock",
           "heirloom", "honest sailor", "hour-long film", "oval mirror",
           "upside-down cup", "open book", "orange kite", "icy mountain",
           "animated character", "earring"),
}
FRAMES = (
    "I drew {} in my notebook.",
    "She described {} to her friend.",
    "We saw pictures of {}.",
    "He pointed to {} in the illustration.",
    "They talked about {} yesterday.",
    "The artist painted {}.",
    "I remember seeing {} in the movie.",
    "She showed me photographs of {}.",
)

# A and B receive the same number of natural and original synthetic rows.
# A approximately preserves the observed a/an imbalance; B is balanced.
# Comparison A/B tests the curriculum package, not pure frequency alone.
QUOTAS = {
    "control": {"natural": {"a": 57, "an": 7}, "synthetic": {"a": 171, "an": 21}},
    "articles": {"natural": {"a": 32, "an": 32}, "synthetic": {"a": 96, "an": 96}},
}


def article_hits(text):
    return [(a.lower(), word.lower()) for a, word in ARTICLE.findall(text)]


def clean_supplement(text, blocked_words, forbidden, tok, context, article):
    hits = article_hits(text)
    return (len(hits) == 1 and hits[0][0] == article
            and hits[0][1] not in blocked_words and key(text) not in forbidden
            and UNK not in tok.encode(text)
            and len(tok.prompt(PROMPTS["en"])) + len(tok.encode(text)) <= context)


def select_curriculum(pool, quotas, seed):
    rng = random.Random(seed)
    out = []
    for source in ("natural", "synthetic"):
        for article in ("a", "an"):
            options = sorted(pool[source][article], key=lambda r: key(r["text"]))
            n = quotas[source][article]
            if len(options) < n:
                raise ValueError(f"insufficient {source}/{article}: {len(options)} < {n}")
            out.extend(rng.sample(options, n))
    return out


def prepare(a):
    model,tok,meta,groups,dev,known,seq,selected,rows,base = base_prepare(a)
    prefixes = {lang: tok.prompt(PROMPTS[lang]) for lang in PROMPTS}
    base_keys = set()
    replay = []
    for i, lang in enumerate(PROMPTS):
        choices = []
        for x,y in seq:
            if x[:len(prefixes[lang])] != prefixes[lang]:
                continue
            base_keys.add(key(tok.decode([t for t in y if t >= RESERVED])))
            choices.append((x,y))
        if len(choices) < REPLAY_PER_LANGUAGE:
            raise ValueError("insufficient matched replay "+lang)
        replay.extend(random.Random(792100+i).sample(choices, REPLAY_PER_LANGUAGE))
    held = {key(r["text"]) for split in ("valid", "old_valid") for r in rows[split]}
    held.update(key(t) for p in dev for t in (p.good,p.bad))
    blocked = {word for p in dev if p.lang == "en" and p.family.endswith("article")
               for t in (p.good,p.bad) for _,word in article_hits(t)}
    pool = {source: {art: [] for art in ("a","an")} for source in QUOTAS["control"]}
    natural_forbidden = base_keys | held
    all_train_keys = {key(r["text"]) for r in rows["train"]}
    for r in rows["train"]:
        if r["lang"] != "en":
            continue
        text = r["text"]
        hits = article_hits(text)
        if len(hits) != 1:
            continue
        art = hits[0][0]
        if clean_supplement(text, blocked, natural_forbidden, tok, model.config.context, art):
            pool["natural"][art].append({"text": text, "source": "natural",
                                         "article": art, "id": str(r["id"])})
    synthetic_forbidden = natural_forbidden | all_train_keys
    seen = set()
    for art,nouns in NOUNS.items():
        for noun in nouns:
            for frame in FRAMES:
                text = frame.format(art+" "+noun)
                k = key(text)
                if k in seen or not clean_supplement(text, blocked, synthetic_forbidden,
                                                     tok, model.config.context, art):
                    continue
                seen.add(k)
                pool["synthetic"][art].append({"text":text, "source":"synthetic",
                                               "article":art})
    curricula = {arm: select_curriculum(pool, q, 792200)
                 for arm,q in QUOTAS.items()}
    curricula["articles_ul"] = curricula["articles"]
    arm_seq = {arm: replay+[tok.sequence(Example("article-supplement",
                            PROMPTS["en"], r["text"]), model.config.context) for r in supp]
               for arm,supp in curricula.items()}
    sig = {"version": VERSION, "base": base,
           "script_sha256": digest(Path(__file__)),
           "seed": SEED, "batch": BATCH, "lr": LR, "noise_rate": NOISE,
           "replay_per_language": REPLAY_PER_LANGUAGE, "quotas": QUOTAS,
           "curriculum_sha256": {k: bank_digest(v) for k,v in curricula.items()},
           "steps_per_epoch": (len(arm_seq["control"])+BATCH-1)//BATCH,
           "weight": WEIGHT, "interval": INTERVAL, "aux_batch": AUX_BATCH,
           "refresh_steps": a.refresh_steps, "mine_per_mode": a.mine_per_refresh}
    info = {"pool_sizes": {s:{k:len(v) for k,v in p.items()} for s,p in pool.items()},
            "excluded_diagnostic_following_words": sorted(blocked),
            "curricula": curricula,
            "limitations": "Natural supplements are outside the v078 CE corpus, not necessarily unseen historically. New synthetic examples are exact-disjoint from known train/dev/valid; sealed test is not read and semantic overlap is not guaranteed absent."}
    return model,tok,meta,groups,dev,known | {key(r["text"]) for r in rows["train"]},arm_seq,selected,rows,sig,info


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


def broad_hits(ids):
    """Conservative candidates: strict loops or repeated >=6-token spans,
    non-overlapping, within 6 intervening tokens; no inference intervention.
    A repeated span is not necessarily a linguistic error.
    """
    found = dict(loop_hits(ids))
    last = {}
    for end in range(1, len(ids)+1):
        for width in range(6, min(12,end)+1):
            start = end-width
            block = tuple(ids[start:end])
            if any(t < RESERVED for t in block):
                continue
            starts = last.setdefault(block, [])
            if any(0 <= start - (p+width) <= 6 for p in starts):
                if len(found.get(end-1, ())) < width:
                    found[end-1] = block
            starts.append(start)
    return sorted(found.items())


def mine(model, tok, candidates, natural, budget, seed):
    candidates = list(candidates)
    random.Random(seed).shuffle(candidates)
    banks = {mode: [] for mode in MODES}
    review = []
    prompt = tok.prompt(PROMPTS["en"])
    was_training = model.training
    try:
        for mode, temperature in MODES.items():
            seen = set()
            for i,(source_id,prefix,gold) in enumerate(candidates[:budget]):
                before = tok.encode(prefix)
                rollout_seed = SEED if mode == "greedy" else seed*1009+i+1
                result = trace(model,tok,PROMPTS["en"],prefix,temperature,rollout_seed)
                response = before+result["generated_token_ids"]
                strict = dict(loop_hits(response))
                kept = 0
                for pos,block in broad_hits(response):
                    if pos < len(before) or block in natural or response[:pos+1] == gold[:pos+1]:
                        continue
                    if pos not in strict and len(re.findall(r"[A-Za-z]+",tok.decode(list(block)))) < 2:
                        continue
                    context = (prompt+response[:pos])[-model.config.context:]
                    bad = response[pos]
                    identity = (tuple(context),bad)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    banks[mode].append({"lang":"en","source_id":source_id,
                                        "context":context,"bad":bad})
                    review.append({"mode":mode,"source_id":source_id,"prefix":prefix,
                                   "output":result["output"],"target_pos":pos,
                                   "block":tok.decode(list(block)),
                                   "strict":pos in strict,"human_error_label":None})
                    kept += 1
                    if kept == 2:
                        break
    finally:
        model.train(was_training)
    return banks,review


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
    model,tok,meta,groups,dev,known,arm_seq,selected,rows,sig,info=p
    sig = dict(sig, arm=a.arm)
    seq = arm_seq[a.arm]
    use_ul = a.arm == "articles_ul"
    if use_ul:
        candidates, natural = mining_inputs(tok, seq, selected, rows, dev)
        # Protect observed natural repetitions using every existing English
        # train sentence as well as the actual C-arm replay and supplements.
        for r in rows["train"]:
            if r["lang"] == "en":
                natural.update(block for _,block in broad_hits(tok.encode(r["text"])))
        for _, y in seq:
            natural.update(block for _,block in broad_hits([t for t in y if t >= RESERVED]))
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
    write_json(out/"curriculum.json", {"pool_sizes":info["pool_sizes"],
               "excluded_diagnostic_following_words":info["excluded_diagnostic_following_words"],
               "supplements":info["curricula"][a.arm],"limitations":info["limitations"]})
    print(json.dumps({"arm":a.arm,"train_count":len(seq),"signature":sig,
                      "pool_sizes":info["pool_sizes"]}),flush=True)
    for epoch in range(start,a.epochs+1):
        rng=random.Random(76100+epoch)
        noisy=[(corrupt_context(x,y,rng,NOISE)[0],y) for x,y in seq]
        loader=DataLoader(noisy,batch_size=BATCH,shuffle=True,collate_fn=_collate,
                          generator=torch.Generator().manual_seed(SEED+epoch))
        aux_rng=random.Random(77100+epoch)
        refreshes = []
        review = []
        exposure = {mode: 0 for mode in MODES}
        model.train()
        total=count=aux_total=aux_count=0
        for step,(x,y) in enumerate(loader,1):
            if use_ul and (step - 1) % a.refresh_steps == 0:
                with torch.random.fork_rng(devices=[]):
                    banks, mined_review = mine(model,tok,candidates,natural,a.mine_per_refresh,
                                              792000+1000*epoch+step)
                review.extend(dict(r,step=step) for r in mined_review)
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
        if use_ul:
            write_json(out/("mining_review_%02d.json"%epoch),review)
        atomic_state(torch,latest,{"signature":sig,"epoch":epoch,"model":model.state_dict(),
                     "optimizer":optimizer.state_dict(),"rng":torch.get_rng_state()})
    print("Training finished:",out,flush=True)


def compare(a,p):
    from papiti_lm.model import load_checkpoint
    ref,tok,meta,groups,dev,known,arm_seq,selected,rows,sig,info=p
    common = sig
    models=[("reference",ref)]
    for arm in ARMS:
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
        model_known = known | {key(r["text"]) for r in info["curricula"].get(name, [])}
        for lang in PROMPTS:
            for temp,seed in ((0.,42),(.8,2026)):
                group=[]
                for prefix in dict.fromkeys((*PREFIXES[lang],*NEW_PREFIXES[lang])):
                    if UNK in tok.encode(prefix):
                        continue
                    r=trace(model,tok,PROMPTS[lang],prefix,temp,seed)
                    r.update(lang=lang,prefix=prefix,temperature=temp,seed=seed,
                             exact_training_match=key(r["output"]) in model_known)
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
        pairs = pair_details(model,tok,dev)
        article_scores = {art: {"n":0,"mean_wins":0,"sum_wins":0} for art in ("a","an")}
        for pair in pairs:
            if not pair["family"].endswith("article"):
                continue
            good, bad = article_hits(pair["good"]), article_hits(pair["bad"])
            if len(good) != 1 or len(bad) != 1 or good[0][0] == bad[0][0]:
                continue
            group = article_scores[good[0][0]]
            group["n"] += 1
            group["mean_wins"] += int(pair["mean_win"])
            group["sum_wins"] += int(pair["sum_win"])
        result={"model":name,**metrics(model,tok,groups,dev),"generation":summary,
                "article_by_correct_form":article_scores,
                "validation_rollouts":{l:rollout_audit(model,tok,samples[l],24) for l in PROMPTS}}
        print(json.dumps(result,ensure_ascii=False),flush=True)
        results.append(dict(result,records=records,grammar_pair_details=pairs))
        review.extend((name,i,r) for i,r in enumerate(records))
    write_json(a.output_dir/("compare_epoch_%02d.json"%a.epoch),
               {"results":results,"signature":common,"sealed_test_read":False,
                "primary_metrics":["en/old/article","en/new/article","en/0.0 repeat_rate","en/0.8 repeat_rate"],
                "curriculum":info,
                "limitations":"A/B compare supplement packages; B/C isolate UL. Heuristic repetitions are not guaranteed errors. One seed, no independent sealed-test or human fluency judgments."})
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
    p.add_argument("mode",choices=("prepare","train","compare"))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--start-checkpoint", type=Path, default=START)
    p.add_argument("--mine-per-refresh", type=int, default=64,
                   help="English training prefixes per mode per refresh (total rollouts are twice this)")
    p.add_argument("--refresh-steps", type=int, default=50)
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
    if a.mode == "prepare":
        info = prepared[-1]
        write_json(a.output_dir/"curricula.json",info)
        print(json.dumps({"pool_sizes":info["pool_sizes"],
                          "supplement_counts":{k:len(v) for k,v in info["curricula"].items()},
                          "quotas":QUOTAS,"steps_per_epoch":prepared[-2]["steps_per_epoch"]},
                         ensure_ascii=False),flush=True)
    elif a.mode == "train":
        train(a,prepared)
    else:
        compare(a,prepared)


if __name__=="__main__":
    main()
