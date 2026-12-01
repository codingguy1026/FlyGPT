"""v0.7.5: matched scratch models on expanded authentic sentence data.

Both tokenizer arms use the same training sentences, model width, layers,
batch order, optimizer settings and epoch budget. Vocabulary/parameter counts
and token budgets differ. Old v073 is a separate reference, not a matched arm.
No production switch, runtime filters or frozen-test evaluation.
"""
from __future__ import annotations

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

from papiti_lm.corpus import DigitSubwordTokenizer, UNK, _merge_pair
from papiti_lm.grammar_curriculum import Pair, eligible_pairs
from papiti_lm.completion_curriculum import diagnostics, NEW_PREFIXES
from scripts.train_papiti_foundation import (
    PROMPTS, examples, key, digest, load_split, train_tokenizer, atomic_state,
)
from scripts.eval_papiti_robust import PREFIXES, trace
from scripts.train_papiti_grammar import pair_scores

ROOT=Path("artifacts/papiti_v075_data")
OUT=Path("artifacts/papiti_v075_expanded")
OLD=Path("artifacts/papiti_v070_data")
REFERENCE=Path("artifacts/papiti_v073_grammar/grammar/epoch_03.pt")
SEED, BATCH, LR, WIDTH = 42, 24, .0007, 192


class CachedTokenizer(DigitSubwordTokenizer):
    """Identical BPE segmentation; cache repeated chunks, not answers."""
    def __init__(self,tokens,merges):
        super().__init__(tokens,merges)
        self._chunk_ids=lru_cache(maxsize=200000)(self._encode_chunk)

    def _encode_chunk(self,chunk):
        pieces=list(chunk)
        for pair in self.merges:
            if len(pieces)<2:
                break
            pieces=_merge_pair(pieces,pair)
        return tuple(self.char_to_id.get(p,UNK) for p in pieces)

    def encode(self,text):
        return [i for chunk in self._chunks(text) for i in self._chunk_ids(tuple(chunk))]


def dataset(root):
    m=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    rows={s:load_split(root,m,s) for s in ("train","valid","old_valid")}
    keys={s:{key(r["text"]) for r in v} for s,v in rows.items()}
    if any(len(keys[s])!=len(v) for s,v in rows.items()):
        raise ValueError("duplicate data")
    if any(keys[a]&keys[b] for a,b in (("train","valid"),("train","old_valid"),("valid","old_valid"))):
        raise ValueError("split overlap")
    if m.get("version")!="v0.7.5-expanded":
        raise ValueError("wrong data version")
    return m,rows


def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def encode_rows(tok,rows,context=256):
    grouped={}
    for lang in PROMPTS:
        subset=[x for x in examples(rows) if x.group=="foundation-"+lang]
        seq=[tok.sequence(x,context) for x in subset]
        grouped[lang]=(seq,sum(len(x.assistant)+1 for x in subset),
                       sum(y==UNK for _,ys in seq for y in ys))
    return grouped


def score(model,groups):
    from papiti_lm.cli import _evaluate
    result={}
    for split,by_lang in groups.items():
        langs={}
        for lang,(seq,chars,unknown) in by_lang.items():
            langs[lang]=dict(_evaluate(model,seq,BATCH,chars),
                             unknown_targets=unknown,
                             target_tokens=sum(sum(y!=-100 for y in ys) for _,ys in seq))
        result[split]={"languages":langs,
                       "macro_char_nll":sum(v["char_nll"] for v in langs.values())/2}
    return result


def signature(m,merges):
    return {"train":m["splits"]["train"]["sha256"],"valid":m["splits"]["valid"]["sha256"],
            "old_valid":m["splits"]["old_valid"]["sha256"],"merges":merges,
            "seed":SEED,"batch":BATCH,"lr":LR,"width":WIDTH,"layers":3,"context":256,
            "script_sha256":digest(Path(__file__))}


def train(a):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import ModelConfig,PapitiTransformer,save_checkpoint
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(SEED)
    m,rows=dataset(a.data_dir)
    sig=signature(m,a.merges)
    out=a.output_dir/str(a.merges)
    out.mkdir(parents=True,exist_ok=True)
    latest=out/"latest.pt"
    state=None
    if a.resume:
        state=torch.load(latest,map_location="cpu",weights_only=True)
        if state["signature"]!=sig:
            raise ValueError("resume signature mismatch")
        tok=CachedTokenizer(state["tokens"],state["merges"])
    else:
        if latest.exists() or any(out.glob("epoch_*.pt")):
            raise ValueError("existing run; use --resume or a new output directory")
        print(json.dumps({"stage":"train_only_bpe","merges":a.merges,
                          "sentences":len(rows["train"])}),flush=True)
        learned=train_tokenizer(examples(rows["train"]),a.merges)
        tok=CachedTokenizer(learned.characters,learned.merges)
    model=PapitiTransformer(ModelConfig(tok.vocab_size,context=256,d_model=WIDTH,heads=4,layers=3))
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
    start=1
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start=state["epoch"]+1
    else:
        torch.manual_seed(SEED)
    print(json.dumps({"stage":"encode","vocab":tok.vocab_size,"actual_merges":len(tok.merges)}),flush=True)
    seq=[tok.sequence(x,256) for x in examples(rows["train"])]
    groups={s:encode_rows(tok,rows[s]) for s in ("valid","old_valid")}
    print(json.dumps({"version":"v0.7.5","merges":a.merges,"start_epoch":start,
                      "parameters":sum(p.numel() for p in model.parameters()),
                      "vocab":tok.vocab_size,"train_sentences":len(seq),
                      "train_target_tokens":sum(sum(y!=-100 for y in ys) for _,ys in seq),
                      "signature":sig,"initialization":"scratch",
                      "sealed_test_scored":False}),flush=True)
    for epoch in range(start,a.epochs+1):
        loader=DataLoader(seq,batch_size=BATCH,shuffle=True,collate_fn=_collate,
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
                print(json.dumps({"merges":a.merges,"epoch":epoch,"step":step,
                                  "steps":len(loader),"train_nll":total/count}),flush=True)
        result=score(model,groups)
        result.update(epoch=epoch,train_nll=total/count)
        print(json.dumps({"merges":a.merges,**result},ensure_ascii=False),flush=True)
        save_checkpoint(out/("epoch_%02d.pt"%epoch),model,tok,
                        {"version":"v0.7.5-expanded","epoch":epoch,"signature":sig,
                         "macro_char_nll":result["valid"]["macro_char_nll"],
                         "initialization":"scratch","license":m["license"]})
        write_json(out/("metrics_%02d.json"%epoch),result)
        atomic_state(torch,latest,{"signature":sig,"epoch":epoch,"model":model.state_dict(),
                     "optimizer":optimizer.state_dict(),"rng":torch.get_rng_state(),
                     "tokens":tok.characters,"merges":tok.merges})
    print("Training finished:",out,flush=True)


def compare(a):
    import torch
    from papiti_lm.model import load_checkpoint
    torch.set_num_threads(min(4,torch.get_num_threads()))
    m,rows=dataset(a.data_dir)
    old_model,old_tok,old_meta=load_checkpoint(a.reference)
    if (old_meta.get("version"),old_meta.get("arm"),old_meta.get("epoch"))!=("v0.7.3-grammar","grammar",3):
        raise ValueError("wrong reference checkpoint")
    models=[("v073",old_model,CachedTokenizer(old_tok.characters,old_tok.merges))]
    for merges in (512,1024):
        path=a.output_dir/str(merges)/("epoch_%02d.pt"%a.epoch)
        model,tok,meta=load_checkpoint(path)
        if meta.get("signature")!=signature(m,merges) or meta.get("epoch")!=a.epoch:
            raise ValueError("candidate mismatch")
        models.append((str(merges),model,CachedTokenizer(tok.characters,tok.merges)))
    old_manifest=json.loads((OLD/"manifest.json").read_text(encoding="utf-8"))
    if old_meta["signature"]["train"]!=old_manifest["splits"]["train"]["sha256"] or old_meta["signature"]["valid"]!=old_manifest["splits"]["valid"]["sha256"]:
        raise ValueError("original data mismatch")
    base=load_split(OLD,old_manifest,"train")
    old_valid=load_split(OLD,old_manifest,"valid")
    old_keys={key(r["text"]) for r in base}
    held={key(r["text"]) for r in old_valid}
    old_grammar=eligible_pairs(old_tok,"train",old_keys|held)
    old_grammar_keys={key(s) for p in old_grammar for s in (p.good,p.bad)}
    old_dev=eligible_pairs(old_tok,"dev",old_keys|held|old_grammar_keys)
    expanded_keys={key(r["text"]) for r in rows["train"]}
    old_seen=old_keys|{key(p.good) for p in old_grammar}
    dev=[]
    seen=expanded_keys|old_seen
    for bank, pairs in (("old",old_dev),("new",list(diagnostics()))):
      for p in pairs:
        k={key(p.good),key(p.bad)}
        if len(k)!=2 or k&seen:
            continue
        if any(UNK in t.encode(s) for _,_,t in models for s in (p.good,p.bad)):
            continue
        dev.append(Pair(p.lang,bank+"/"+p.family,p.good,p.bad))
        seen.update(k)
    # Common-known evaluation avoids giving an UNK-heavy tokenizer artificial credit.
    common={s:[r for r in rows[s] if all(UNK not in t.encode(r["text"])
                   for _,_,t in models)] for s in ("valid","old_valid")}
    for s in common:
        if {r["lang"] for r in common[s]}!=set(PROMPTS):
            raise ValueError("no common-known coverage")
    cases=[]
    for lang in PROMPTS:
        prefixes=list(dict.fromkeys((*PREFIXES[lang],*NEW_PREFIXES[lang])))
        for prefix in prefixes:
            if all(UNK not in t.encode(prefix) for _,_,t in models):
                cases.extend((lang,prefix,temp,seed) for temp,seed in ((0.,42),(.8,2026)))
    results=[]
    for name,model,tok in models:
        groups={s:encode_rows(tok,rows[s]) for s in ("valid","old_valid")}
        groups.update({s+"_common":encode_rows(tok,v) for s,v in common.items()})
        metrics=score(model,groups)
        pairs=pair_scores(model,tok,dev) if dev else {}
        records=[]
        known=old_seen if name=="v073" else expanded_keys
        for lang,prefix,temp,seed in cases:
            r=trace(model,tok,PROMPTS[lang],prefix,temp,seed)
            r.update(lang=lang,prefix=prefix,temperature=temp,seed=seed,
                     exact_copy=key(r["output"]) in known,human_fluent=None,
                     human_complete=None,human_coherent=None)
            records.append(r)
            print(json.dumps({"model":name,**{k:v for k,v in r.items()
                  if k not in ("generated_token_ids","generated_pieces")}},ensure_ascii=False),flush=True)
        summary={"n":len(records),"eos":sum(r["eos"] for r in records),
                 "repeated_cases":sum(r["repeated_trigrams"]>0 for r in records),
                 "repeat_trigrams":sum(r["repeated_trigrams"] for r in records),
                 "exact_copies":sum(r["exact_copy"] for r in records)}
        print(json.dumps({"model":name,"metrics":metrics,"grammar_diagnostics":pairs,
                          "generation":summary},ensure_ascii=False),flush=True)
        results.append({"model":name,"metrics":metrics,"grammar_diagnostics":pairs,
                        "generation":summary,"records":records})
    write_json(a.output_dir/("compare_epoch_%02d.json"%a.epoch),
               {"results":results,"common_counts":{k:len(v) for k,v in common.items()},
                "pair_count":len(dev),"human_review_required":True,"sealed_test_scored":False,
                "limitations":"Different vocab sizes and token budgets; 80-token generation cap is not equal character length. v073 is not a matched arm."})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","compare"))
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--merges",type=int,choices=(512,1024),default=512)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--epoch",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.epochs<=10 or not 1<=a.epoch<=10:
        p.error("epochs and epoch must be 1..10")
    (train if a.mode=="train" else compare)(a)


if __name__=="__main__":
    main()
