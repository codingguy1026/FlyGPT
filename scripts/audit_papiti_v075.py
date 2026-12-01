"""Read-only diagnostics for v073 and v075-warm. Never train or read sealed test.

Run on the Codespace containing the local checkpoints and expanded data.
No raw corpus sentences or generated text printed; report aggregate metrics.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from papiti_lm.corpus import EOS, UNK, PAD, RESERVED, Example
from scripts.train_papiti_foundation import PROMPTS, key, digest
from scripts.train_papiti_v075 import ROOT, REFERENCE, CachedTokenizer, dataset, write_json
from scripts.train_papiti_robust import corrupt_context
from scripts.eval_papiti_robust import trace
from scripts.train_papiti_v075_warm import OUT

CANDIDATE=OUT/"epoch_01.pt"


def describe(rows,tok):
    result={}
    for lang in PROMPTS:
        group=[r for r in rows if r["lang"]==lang]
        tokens=Counter()
        authors=Counter()
        words=Counter()
        chars=0
        lengths=[]
        unknown_rows=0
        near=Counter()
        for r in group:
            text=r["text"]
            ids=tok.encode(text)
            tokens.update(ids)
            chars+=len(text)
            lengths.append(len(ids))
            unknown_rows+=UNK in ids
            authors[r.get("author") or "(unattributed)"]+=1
            words.update(re.findall(r"[^\W\d_]+",text.casefold()))
            near[re.sub(r"\d+","<number>",key(text))]+=1
        result[lang]={
            "sentences":len(group),"response_tokens":sum(lengths),
            "tokens_per_character":sum(lengths)/max(1,chars),
            "unknown_rows":unknown_rows,"unknown_tokens":tokens[UNK],
            "single_character_token_fraction":sum(n for i,n in tokens.items()
                if i>=RESERVED and len(tok.decode([i]))==1)/max(1,sum(lengths)),
            "top_10_token_mass":sum(n for _,n in tokens.most_common(10))/max(1,sum(lengths)),
            "top_author_fraction":max(authors.values(),default=0)/max(1,len(group)),
            "top_5_author_fraction":sum(n for _,n in authors.most_common(5))/max(1,len(group)),
            "word_types":len(words),"tom_word_count":words["tom"],"mary_word_count":words["mary"],
            "ko_tom_substring_rows":sum("톰" in r["text"] for r in group),
            "ko_mary_substring_rows":sum("메리" in r["text"] for r in group),
            "number_normalized_duplicate_excess":sum(n-1 for n in near.values()),
        }
    return result


def invariants(model,tok,raw_tok,rows):
    import torch
    from papiti_lm.cli import _collate
    model.eval()
    checks=Counter()
    seq=[]
    for r in rows:
        item=Example("audit",PROMPTS[r["lang"]],r["text"])
        answer=raw_tok.encode(item.assistant)
        prefix=raw_tok.prompt(item.user)
        x,y=tok.sequence(item,model.config.context)
        checks["rows"]+=1
        checks["cached_equivalence_fail"]+=tok.encode(item.assistant)!=answer or tok.prompt(item.user)!=prefix
        checks["roundtrip_fail"]+=tok.decode(answer)!=item.assistant
        checks["alignment_fail"]+=(x!=prefix+answer or
            y!=[-100]*(len(prefix)-1)+answer+[EOS])
        z,n=corrupt_context(x,y,random.Random(17),.08)
        changed=[i for i,(a,b) in enumerate(zip(x,z)) if a!=b]
        checks["noise_changed_positions"]+=len(changed)
        for i in changed:
            earlier=[x[j] for j in range(len(prefix),i) if x[j]>=RESERVED]
            checks["noise_invariant_fail"]+=i<len(prefix) or z[i] not in earlier
        if UNK not in x and len(answer)>=5:
            seq.append((x,y))
    if not seq:
        raise ValueError("no encodable examples for invariant checks")
    x,y=seq[0]
    split=len(x)//2
    altered=x[:split]+[x[-1] if i!=x[-1] else RESERVED for i in x[split:]]
    with torch.inference_mode():
        a=model(torch.tensor([x]))
        b=model(torch.tensor([altered]))
        padded=torch.tensor([x+[PAD]*3]) if len(x)+3<=model.config.context else torch.tensor([x])
        c=model(padded)[:,:len(x)]
        checks["causal_future_invariance_fail"]=int(not torch.allclose(a[:,:split],b[:,:split],atol=1e-5,rtol=1e-5))
        checks["right_padding_invariance_fail"]=int(not torch.allclose(a,c,atol=1e-5,rtol=1e-5))
        inp,tgt=_collate(seq[:4])
        logits=model(inp).log_softmax(-1)
        mask=tgt.ne(-100)
        manual=-logits.gather(-1,tgt.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)[mask].mean()
        checks["loss_reduction_fail"]=int(not torch.allclose(model.loss(inp,tgt),manual,atol=1e-5,rtol=1e-5))
    return dict(checks)


def conditional_audit(model,tok,rows):
    """Gold-history accuracy/EOS and a one-token greedy error perturbation."""
    import torch
    from papiti_lm.cli import _collate
    model.eval()
    rng=random.Random(75091)
    seq=[tok.sequence(Example("audit",PROMPTS[r["lang"]],r["text"]),model.config.context) for r in rows]
    totals=Counter()
    with torch.inference_mode():
        for start in range(0,len(seq),16):
            batch=seq[start:start+16]
            x,y=_collate(batch)
            logp=model(x).log_softmax(-1)
            mask=y.ne(-100)
            nonfinal=mask & y.ne(EOS)
            final=y.eq(EOS)
            picks=logp.clone()
            picks[:,:,:RESERVED]=-float("inf")
            picks[:,:,EOS]=logp[:,:,EOS]
            greedy=picks.argmax(-1)
            gold=logp.gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
            totals["tokens"]+=int(mask.sum())
            totals["gold_nll_sum"]+=float(-gold[mask].sum())
            totals["gold_top1"]+=int((greedy.eq(y)&mask).sum())
            totals["nonfinal_tokens"]+=int(nonfinal.sum())
            totals["early_eos_top1"]+=int((greedy.eq(EOS)&nonfinal).sum())
            totals["nonfinal_eos_prob_sum"]+=float(logp[:,:,EOS][nonfinal].exp().sum())
            totals["final_tokens"]+=int(final.sum())
            totals["final_eos_top1"]+=int((greedy.eq(EOS)&final).sum())
            totals["final_eos_prob_sum"]+=float(logp[:,:,EOS][final].exp().sum())
            perturb=x.clone()
            selected=[]
            for j,(source,target) in enumerate(batch):
                # Input i is the previous target; measure the next gold token at i.
                options=[i for i in range(1,len(source)) if target[i-1]>=RESERVED
                         and target[i]>=RESERVED]
                if not options:
                    continue
                i=rng.choice(options)
                g=logp[j,i-1,RESERVED:].argmax().item()+RESERVED
                perturb[j,i]=g
                selected.append((j,i,g!=source[i]))
            changed=[(j,i) for j,i,c in selected if c]
            totals["perturbation_trials"]+=len(selected)
            totals["changed_trials"]+=len(changed)
            if changed:
                after=model(perturb).log_softmax(-1)
                for j,i in changed:
                    target=int(y[j,i])
                    totals["changed_clean_nll"]+=float(-logp[j,i,target])
                    totals["changed_perturbed_nll"]+=float(-after[j,i,target])
    n=totals["changed_trials"]
    return {
        "supervised_tokens":totals["tokens"],
        "gold_history_nll":totals["gold_nll_sum"]/totals["tokens"],
        "gold_history_top1":totals["gold_top1"]/totals["tokens"],
        "early_eos_top1_rate":totals["early_eos_top1"]/totals["nonfinal_tokens"],
        "early_eos_mean_probability":totals["nonfinal_eos_prob_sum"]/totals["nonfinal_tokens"],
        "final_eos_top1_rate":totals["final_eos_top1"]/totals["final_tokens"],
        "final_eos_mean_probability":totals["final_eos_prob_sum"]/totals["final_tokens"],
        "one_token_trials":totals["perturbation_trials"],"changed_trials":n,
        "changed_clean_nll":totals["changed_clean_nll"]/n if n else None,
        "changed_perturbed_nll":totals["changed_perturbed_nll"]/n if n else None,
        "changed_nll_increase":(totals["changed_perturbed_nll"]-totals["changed_clean_nll"])/n if n else None,
    }


def rollout_audit(model,tok,rows,limit):
    """Fresh validation-derived word prefixes, not old fixed diagnostic prompts."""
    selected=[]
    for r in rows:
        chunks=list(re.finditer(r"\S+\s+",r["text"]))
        if not chunks:
            continue
        prefix=r["text"][:chunks[min(1,len(chunks)-1)].end()]
        if len(prefix)>=len(r["text"]) or UNK in tok.encode(prefix):
            continue
        selected.append((r["lang"],prefix))
        if len(selected)>=limit:
            break
    result={}
    for temp in (0.,.8):
        records=[trace(model,tok,PROMPTS[lang],prefix,temp,75000+i,max_tokens=80)
                 for i,(lang,prefix) in enumerate(selected)]
        n=len(records)
        opp=sum(max(0,r["new_token_count"]-2) for r in records)
        repeats=sum(r["repeated_trigrams"] for r in records)
        noncanonical=0
        for r,(_,prefix) in zip(records,selected):
            actual=tok.encode(prefix)+r["generated_token_ids"]
            noncanonical+=actual!=tok.encode(r["output"])
        result[str(temp)]={"n":n,"eos":sum(r["eos"] for r in records),
            "empty":sum(r["new_token_count"]==0 for r in records),
            "repeated_cases":sum(r["repeated_trigrams"]>0 for r in records),
            "repeat_trigrams":repeats,"repeat_rate":repeats/opp if opp else None,
            "noncanonical_bpe_paths":noncanonical,
            "mean_generated_tokens":mean(r["new_token_count"] for r in records) if n else None}
    return result


def main():
    import torch
    from papiti_lm.model import load_checkpoint
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--candidate",type=Path,default=CANDIDATE)
    p.add_argument("--sample",type=int,default=64)
    p.add_argument("--rollouts",type=int,default=12)
    p.add_argument("--output",type=Path,default=Path("artifacts/papiti_v075_audit/report.json"))
    a=p.parse_args()
    if not 8<=a.sample<=256 or not 1<=a.rollouts<=a.sample:
        p.error("sample 8..256; rollouts 1..sample")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    manifest,rows=dataset(a.data_dir)
    ref,raw,rm=load_checkpoint(a.reference)
    warm,wt,wm=load_checkpoint(a.candidate)
    if (raw.characters,raw.merges)!=(wt.characters,wt.merges):
        raise ValueError("different tokenizers")
    if wm.get("signature",{}).get("reference_sha256")!=digest(a.reference):
        raise ValueError("candidate reference mismatch")
    for s in ("train","valid","old_valid"):
        if wm["signature"].get(s)!=manifest["splits"][s]["sha256"]:
            raise ValueError("data mismatch "+s)
    tok=CachedTokenizer(raw.characters,raw.merges)
    report={"data_hashes":{s:v["sha256"] for s,v in manifest["splits"].items()},
            "reference_sha256":digest(a.reference),"candidate_sha256":digest(a.candidate),
            "sealed_test_read":False,"training_performed":False,
            "limitations":"Expanded foundation corpus statistics, not exact warm subset. Perturbation trials use each model's greedy alternative; not a causal comparison of identical errors. Fresh prefixes are derived from validation, not an independent sealed test. No human fluency labels."}
    report["corpus"]={s:describe(rows[s],tok) for s in ("train","valid","old_valid")}
    print(json.dumps({"corpus":report["corpus"]},ensure_ascii=False),flush=True)
    rng=random.Random(75091)
    samples={}
    for lang in PROMPTS:
        group=[r for r in rows["valid"] if r["lang"]==lang and UNK not in tok.encode(r["text"])]
        samples[lang]=rng.sample(group,min(a.sample,len(group)))
    report["models"]={}
    for name,model in (("reference",ref),("warm",warm)):
        checks=invariants(model,tok,raw,samples["ko"]+samples["en"])
        metrics={}
        for lang in PROMPTS:
            metrics[lang]={"conditional":conditional_audit(model,tok,samples[lang]),
                           "rollouts":rollout_audit(model,tok,samples[lang],a.rollouts)}
        report["models"][name]={"invariants":checks,"metrics":metrics}
        print(json.dumps({"model":name,**report["models"][name]},ensure_ascii=False),flush=True)
    write_json(a.output,report)
    print("Audit report:",a.output,flush=True)


if __name__=="__main__":
    main()
