"""Measure decoding effects and compare matched checkpoints, with real token traces."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from papiti_lm.corpus import PAD, BOS, USER, ASSISTANT, EOS, UNK
from scripts.train_papiti_foundation import PROMPTS, key, digest
from scripts.eval_papiti_capacity import load_reference
from scripts.train_papiti_robust import ROOT, REFERENCE, OUT

# Diagnostics only, never passed to training. Neither a sealed test nor
# a corpus-disjoint guarantee.
PREFIXES = {
    "ko": ("", "나는 학교에서 ", "비가 내리면 ", "책을 읽다가 ", "아침에 일어나서 "),
    "en": ("", "I think ", "The little cat ", "We decided to ", "On the way home, "),
}
SETTINGS = ((0., 42), (.5, 42), (.8, 42), (.8, 123))


def repeated_trigram_count(ids):
    grams = Counter(zip(ids, ids[1:], ids[2:]))
    return sum(n-1 for n in grams.values() if n > 1)


def trace(model, tok, prompt, prefix, temperature, seed, max_tokens=80):
    import torch
    with torch.inference_mode():
        model.eval()
        device = next(model.parameters()).device
        before = tok.encode(prefix)
        generated = []
        ids = tok.prompt(prompt) + before
        rng = torch.Generator(device=device).manual_seed(seed)
        stopped = False
        for _ in range(max_tokens):
            window = torch.tensor([ids[-model.config.context:]], device=device)
            logits = model(window)[0, -1].clone()
            # Same reserved-ID handling as the existing generate() function.
            # No word filters, no repetition penalty, no postprocessing.
            logits[[PAD, BOS, USER, ASSISTANT, UNK]] = -float("inf")
            if temperature == 0:
                picked = int(logits.argmax())
            else:
                values, indices = torch.topk(logits / temperature, min(20, logits.numel()))
                slot = torch.multinomial(values.softmax(dim=-1), 1, generator=rng)
                picked = int(indices[slot].item())
            if picked == EOS:
                stopped = True
                break
            generated.append(picked)
            ids.append(picked)
        return {"output": tok.decode(before+generated), "eos": stopped,
                "new_token_count": len(generated),
                "repeated_trigrams": repeated_trigram_count(generated),
                "prefix_unknown_count": before.count(UNK),
                "generated_token_ids": generated,
                "generated_pieces": [tok.decode([i]) for i in generated]}


def examine(root, path, name):
    rows, model, tok, meta = load_reference(root, path)
    known = {key(r["text"]) for r in rows}
    records = []
    for lang, prefixes in PREFIXES.items():
        for prefix in prefixes:
            for temperature, seed in SETTINGS:
                result = trace(model, tok, PROMPTS[lang], prefix, temperature, seed)
                row = dict(result, lang=lang, prefix=prefix, temperature=temperature,
                           seed=seed, copied_training_sentence=key(result["output"]) in known,
                           human_fluent=None)
                records.append(row)
                compact = {k: v for k, v in row.items()
                           if k not in ("generated_pieces", "generated_token_ids")}
                print(json.dumps({"model": name, **compact}, ensure_ascii=False), flush=True)
    summary = []
    for lang in PROMPTS:
        for temp in (0., .5, .8):
            group = [r for r in records if r["lang"] == lang and r["temperature"] == temp]
            summary.append({"lang": lang, "temperature": temp, "n": len(group),
                            "eos_count": sum(r["eos"] for r in group),
                            "repetition_count": sum(r["repeated_trigrams"] > 0 for r in group),
                            "exact_copies": sum(r["copied_training_sentence"] for r in group)})
    print(json.dumps({"model": name, "summary": summary}, ensure_ascii=False), flush=True)
    return {"model": name, "checkpoint": str(path), "metadata": meta,
            "records": records, "summary": summary}, (tok.characters, tok.merges)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["decode", "compare"])
    p.add_argument("--data-dir", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--epoch", type=int, default=4)
    args = p.parse_args()
    if not 1 <= args.epoch <= 20:
        p.error("epoch must be 1..20")
    paths = [("reference", args.reference)]
    if args.mode == "compare":
        paths.extend((arm, args.output_dir / arm / ("epoch_%02d.pt" % args.epoch))
                     for arm in ("clean", "noisy"))
    # Validate comparability before generation.
    ref_digest = digest(args.reference)
    baseline_vocab, arm_signature = None, None
    for name, path in paths:
        _, model, tok, meta = load_reference(args.data_dir, path)
        vocab = (tok.characters, tok.merges)
        if name == "reference":
            baseline_vocab = vocab
        else:
            sig = meta["signature"]
            if (vocab != baseline_vocab or sig["reference_sha256"] != ref_digest
                    or meta["epoch"] != args.epoch or sig["arm"] != name):
                raise ValueError("mismatched reference, vocabulary or epoch")
            common = {k: v for k, v in sig.items() if k not in ("arm", "noise_rate")}
            if arm_signature is not None and arm_signature != common:
                raise ValueError("arms have different training settings")
            arm_signature = common
    results = [examine(args.data_dir, path, name)[0] for name, path in paths]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / (args.mode + ".json")
    report.write_text(json.dumps({"results": results, "test_untouched": True,
                                  "human_review_required": True},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Report saved:", report)


if __name__ == "__main__":
    main()
