"""v0.7.9.1 read-only diagnosis. No training or inference changes.

Reuse fixed-prompt traces, reproduce validation prefix traces, inspect
article/completion pair margins and compare mining detector coverage.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from papiti_lm.corpus import Example, RESERVED, UNK
from scripts.eval_papiti_robust import repeated_trigram_count, trace
from scripts.train_papiti_foundation import PROMPTS, digest
from scripts.train_papiti_v075 import ROOT, REFERENCE, write_json
from scripts.train_papiti_v075_warm import BATCH
from scripts.train_papiti_v077 import loop_hits
from scripts.train_papiti_v079 import (
    OUT as V079_OUT, START, MODES, prepare, mining_inputs,
)

OUT = Path("artifacts/papiti_v0791_diagnosis")


def trigram_hits(ids):
    seen = set()
    hits = []
    for i in range(2, len(ids)):
        gram = tuple(ids[i-2:i+1])
        if gram in seen:
            hits.append((i, gram))
        seen.add(gram)
    return hits


def describe_record(r):
    ids = r["generated_token_ids"]
    repeats = trigram_hits(ids)
    loops = list(loop_hits(ids))
    if len(repeats) != repeated_trigram_count(ids):
        raise ValueError("trigram count mismatch")
    return {**r, "repeat_positions": [i for i, _ in repeats],
            "strict_loop_positions": [i for i, _ in loops],
            "repeat_without_strict_loop": bool(repeats and not loops),
            "review_required": bool(repeats or loops or not r["eos"] or not ids),
            "human_error_label": None}


def summarize(records):
    n = len(records)
    opportunities = sum(max(0, r["new_token_count"] - 2) for r in records)
    repeats = sum(len(r["repeat_positions"]) for r in records)
    return {"n": n, "eos": sum(r["eos"] for r in records),
            "empty_continuations": sum(not r["generated_token_ids"] for r in records),
            "mean_generated_tokens": mean(r["new_token_count"] for r in records) if n else None,
            "repeat_cases": sum(bool(r["repeat_positions"]) for r in records),
            "repeat_trigrams": repeats,
            "repeat_rate": repeats/opportunities if opportunities else None,
            "strict_loop_cases": sum(bool(r["strict_loop_positions"]) for r in records),
            "repeat_without_strict_loop_cases": sum(r["repeat_without_strict_loop"] for r in records)}


def validation_prefixes(rows, tok):
    # Exactly the v079 compare and rollout_audit selection.
    rng = random.Random(76091)
    chosen = {}
    for lang in PROMPTS:
        group = [r for r in rows["valid"] if r["lang"] == lang
                 and UNK not in tok.encode(r["text"])]
        sample = rng.sample(group, min(64, len(group)))
        prefixes = []
        for r in sample:
            chunks = list(re.finditer(r"\S+\s+", r["text"]))
            if not chunks:
                continue
            prefix = r["text"][:chunks[min(1, len(chunks)-1)].end()]
            if len(prefix) >= len(r["text"]) or UNK in tok.encode(prefix):
                continue
            prefixes.append(prefix)
            if len(prefixes) == 24:
                break
        chosen[lang] = prefixes
    return chosen


def validation_records(model, tok, chosen):
    return [describe_record(dict(trace(model, tok, PROMPTS[lang], prefix, temp, 75000+i),
                                 lang=lang, prefix=prefix, temperature=temp, seed=75000+i))
            for lang, prefixes in chosen.items() for temp in MODES.values()
            for i, prefix in enumerate(prefixes)]


def groups(records):
    return {lang+"/"+str(temp): summarize([r for r in records
                if r["lang"] == lang and r["temperature"] == temp])
            for lang in PROMPTS for temp in MODES.values()}


def pair_details(model, tok, pairs):
    import torch
    from torch.utils.data import DataLoader
    from torch.nn.functional import log_softmax
    from papiti_lm.cli import _collate
    pairs = [p for p in pairs if p.lang == "en" and
             (p.family.endswith("article") or p.family.endswith("completion"))]
    seq = [tok.sequence(Example("grammar-"+p.family, PROMPTS[p.lang], text),
                        model.config.context)
           for p in pairs for text in (p.good, p.bad)]
    scores = []
    model.eval()
    with torch.inference_mode():
        for x, y in DataLoader(seq, batch_size=BATCH, collate_fn=_collate):
            mask = y.ne(-100)
            logp = log_softmax(model(x), dim=-1).gather(
                -1, y.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
            sums = logp.masked_fill(~mask, 0).sum(dim=1)
            scores.extend(zip(sums.tolist(), mask.sum(dim=1).tolist()))
    out = []
    for i, p in enumerate(pairs):
        good, ng = scores[2*i]
        bad, nb = scores[2*i+1]
        out.append({"family": p.family, "good": p.good, "bad": p.bad,
                    "good_sum": good, "bad_sum": bad, "good_tokens": ng, "bad_tokens": nb,
                    "sum_margin": good-bad, "mean_margin": good/ng-bad/nb,
                    "sum_win": good > bad, "mean_win": good/ng > bad/nb})
    return out


def corpus_stats(tok, seq):
    prefix = tok.prompt(PROMPTS["en"])
    article_counts = Counter()
    next_words = {a: Counter() for a in ("a", "an", "the")}
    lengths = Counter()
    without = total = 0
    for x, y in seq:
        if x[:len(prefix)] != prefix:
            continue
        ids = [t for t in y if t >= RESERVED]
        words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", tok.decode(ids).lower())
        total += 1
        lengths[len(words)] += 1
        hits = [i for i, w in enumerate(words) if w in next_words]
        without += not hits
        for i in hits:
            a = words[i]
            article_counts[a] += 1
            if i+1 < len(words):
                next_words[a][words[i+1]] += 1
    return {"english_rows": total, "rows_without_explicit_article": without,
            "article_occurrences": dict(article_counts),
            "article_following_word_top20": {a: c.most_common(20) for a, c in next_words.items()},
            "word_length_histogram": dict(sorted(lengths.items())),
            "mean_words": sum(k*v for k,v in lengths.items())/total if total else None,
            "limitations": "Surface counts, not correctness or definite/indefinite semantic labels."}


def training_coverage(model, tok, candidates, natural, budget, seed):
    candidates = list(candidates)
    random.Random(seed).shuffle(candidates)
    candidates = candidates[:budget]
    result = {}
    prompt = tok.prompt(PROMPTS["en"])
    for mode, temp in MODES.items():
        records = []
        seen = set()
        for i, (source, prefix, gold) in enumerate(candidates):
            s = 42 if mode == "greedy" else seed*1009+i+1
            r = describe_record(dict(trace(model, tok, PROMPTS["en"], prefix, temp, s),
                                     lang="en", prefix=prefix, temperature=temp, seed=s,
                                     source_id=source))
            before = tok.encode(prefix)
            response = before + r["generated_token_ids"]
            kept = 0
            for pos, block in loop_hits(response):
                if pos < len(before) or block in natural or response[:pos+1] == gold[:pos+1]:
                    continue
                ident = (tuple((prompt+response[:pos])[-model.config.context:]), response[pos])
                if ident in seen:
                    continue
                seen.add(ident)
                kept += 1
                if kept == 2:
                    break
            r["v079_eligible_strict_targets"] = kept
            # Review candidates only; no assertion that a repeat is linguistically bad.
            r["matches_gold_through_repeat"] = [
                before+ r["generated_token_ids"][:i+1] == gold[:len(before)+i+1]
                for i in r["repeat_positions"]]
            records.append(r)
        result[mode] = {"summary": summarize(records),
                        "strict_targets": sum(r["v079_eligible_strict_targets"] for r in records),
                        "records": records}
    return result


def main():
    import torch
    from papiti_lm.model import load_checkpoint
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--start-checkpoint", type=Path, default=START)
    p.add_argument("--v079-dir", type=Path, default=V079_OUT)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--coverage-per-mode", type=int, default=64)
    p.add_argument("--skip-validation-rollouts", action="store_true")
    p.set_defaults(per_language=2500, author_cap=.15, mine_per_language=128,
                   refresh_steps=100, mine_per_refresh=64)
    a = p.parse_args()
    if not 0 <= a.coverage_per_mode <= 512:
        p.error("coverage-per-mode must be 0..512")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model,tok,meta,_,dev,known,seq,selected,rows,sig = prepare(a)
    previous = json.loads((a.v079_dir/"compare_epoch_01.json").read_text(encoding="utf-8"))
    if previous["signature"] != sig:
        raise ValueError("comparison report signature mismatch")
    fixed = {r["model"]: r["records"] for r in previous["results"]}
    chosen = validation_prefixes(rows, tok)
    candidates, natural = mining_inputs(tok, seq, selected, rows, dev)
    report = {"version": "v0.7.9.1-diagnosis", "training_performed": False,
              "sealed_test_read": False, "signature": sig,
              "script_sha256": digest(Path(__file__)), "corpus": corpus_stats(tok, seq),
              "coverage_seed": 791001,
              "limitations": "Development evaluation, not sealed test. Repeated token trigrams are review candidates, not necessarily errors. Fixed traces reused from matched report.",
              "models": {}}
    for name in ("reference", "control", "unlikelihood"):
        path = a.start_checkpoint if name == "reference" else a.v079_dir/name/"epoch_01.pt"
        if name != "reference":
            model, ct, md = load_checkpoint(path)
            if md.get("signature") != dict(sig, arm=name) or md.get("epoch") != 1 or (
                    ct.characters, ct.merges) != (tok.characters, tok.merges):
                raise ValueError("checkpoint mismatch: "+name)
        records = [describe_record(r) for r in fixed[name]]
        entry = {"checkpoint_sha256": digest(path), "fixed": groups(records),
                 "fixed_records": records, "grammar_pairs": pair_details(model, tok, dev)}
        if not a.skip_validation_rollouts:
            vr = validation_records(model, tok, chosen)
            entry.update(validation=groups(vr), validation_records=vr)
        if name == "reference" and a.coverage_per_mode:
            entry["training_coverage"] = training_coverage(model, tok, candidates, natural,
                                                           a.coverage_per_mode, 791001)
        report["models"][name] = entry
        print(json.dumps({"model": name, "fixed": entry["fixed"],
                          "validation": entry.get("validation"),
                          "coverage": {m: {"summary": v["summary"], "strict_targets": v["strict_targets"]}
                                       for m,v in entry.get("training_coverage", {}).items()}},
                         ensure_ascii=False), flush=True)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(a.output_dir/"report.json", report)
    print("Report saved:", a.output_dir/"report.json", flush=True)


if __name__ == "__main__":
    main()
