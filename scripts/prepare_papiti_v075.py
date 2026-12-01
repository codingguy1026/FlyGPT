"""Build a separate expanded corpus from attributed Tatoeba exports.

The original frozen test is read ONLY for automated exact-key quarantine,
never for training, model scoring, or checkpoint selection. Original files
are not modified. Structural filtering is not human quality verification.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.train_papiti_foundation import (
    key, digest, load_split, supplement_attributed, legacy_exclusions,
)
from papiti_lm.grammar_curriculum import curriculum
from papiti_lm.completion_curriculum import diagnostics, train as completion_rows

OLD = Path("artifacts/papiti_v070_data")
OUT = Path("artifacts/papiti_v075_data")


def prepare(a):
    old = a.old_data.resolve()
    out = a.output.resolve()
    if out == old or out in old.parents or old in out.parents:
        raise ValueError("use a separate data directory")
    if (out / "manifest.json").exists() or any((out / (s+".jsonl")).exists()
        for s in ("train","valid","old_valid")):
        raise ValueError("output already contains a split; use a new directory")
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((old/"manifest.json").read_text(encoding="utf-8"))
    base = load_split(old,m,"train")
    valid = load_split(old,m,"valid")
    # Quarantine only. No test text is persisted in the expanded dataset.
    test_keys = {key(r["text"]) for r in load_split(old,m,"test")}
    excluded = legacy_exclusions() | test_keys | {key(r["text"]) for r in base+valid}
    for p in (*curriculum("train"), *curriculum("dev"), *diagnostics()):
        excluded.update((key(p.good),key(p.bad)))
    excluded.update(key(t) for _,_,t in completion_rows())
    pool = {"ko":[],"en":[]}
    # Reuse official attributed export cache if available.
    sources = supplement_attributed(a.cache or old,pool,excluded,a.per_language)
    counts = {l:len(v) for l,v in pool.items()}
    n = min(counts.values())
    if n < 1000:
        raise ValueError("fewer than 1000 fresh rows per language: "+str(counts))
    # Target includes original training rows plus new training/validation.
    selected = min(n, a.per_language-4500)
    if selected < 1000:
        raise ValueError("target too small")
    new_train, new_valid = [], []
    rng = random.Random(75042)
    for lang,rows in sorted(pool.items()):
        rows.sort(key=lambda r:int(r["id"]))
        rng.shuffle(rows)
        take = rows[:selected]
        nv = min(1000, max(100, selected//20))
        new_valid.extend(take[:nv])
        new_train.extend(take[nv:])
    splits = {"train":base+new_train,"valid":new_valid,"old_valid":valid}
    sets = {s:{key(r["text"]) for r in rows} for s,rows in splits.items()}
    for name,rows in splits.items():
        if len(sets[name]) != len(rows) or sets[name] & test_keys:
            raise ValueError("duplicate or frozen test overlap")
    if (sets["train"] & sets["valid"] or sets["train"] & sets["old_valid"]
            or sets["valid"] & sets["old_valid"]):
        raise ValueError("split overlap")
    for name,rows in splits.items():
        rng.shuffle(rows)
        path = out/(name+".jsonl")
        tmp = path.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
        tmp.replace(path)
    manifest = {
        "version":"v0.7.5-expanded","seed":75042,
        "requested_per_language":a.per_language,"fresh_available_sampled":counts,
        "fresh_selected_per_language":selected,"old_train_count":len(base),
        "new_train_count":len(new_train),"source_manifest_sha256":digest(old/"manifest.json"),
        "old_test_sha256":m["splits"]["test"]["sha256"],
        "test_used_only_for_exact_quarantine":True,
        "license":m["license"]+" + attributed Tatoeba",
        "supplement_sources":m.get("supplement_sources",[])+sources,
        "splits":{name:{"count":len(rows),"sha256":digest(out/(name+".jsonl")),
                         "languages":dict(Counter(r["lang"] for r in rows))}
                  for name,rows in splits.items()},
        "limitations":"Exact deduplication and structural filtering only; not human verified. Near duplicates and translationese may remain.",
    }
    (out/"ATTRIBUTION.txt").write_text(
        (old/"ATTRIBUTION.txt").read_text(encoding="utf-8")+
        "\nExpanded from official Tatoeba per-language detailed exports.\n"
        "Every row retains the source, author (where applicable), and license.\n",
        encoding="utf-8")
    tmp = out/"manifest.tmp"
    tmp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(out/"manifest.json")
    # Balanced review sample; do not publish or train from human judgments yet.
    sample = []
    for lang in ("ko","en"):
        group = [r for r in new_train if r["lang"]==lang]
        sample.extend(dict(r,grammar_ok=None,natural=None,appropriate=None)
                      for r in rng.sample(group,min(100,len(group))))
    (out/"review_sample.json").write_text(json.dumps(sample,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old-data",type=Path,default=OLD)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--cache",type=Path)
    p.add_argument("--per-language",type=int,default=50000)
    p.add_argument("--allow-cc-by",action="store_true",required=True,
                   help="Explicit opt-in to attributed Tatoeba data")
    a=p.parse_args()
    if not 5500 <= a.per_language <= 50000:
        p.error("per-language must be 5500..50000")
    if a.cache:
        a.cache.mkdir(parents=True,exist_ok=True)
    prepare(a)


if __name__=="__main__":
    main()
