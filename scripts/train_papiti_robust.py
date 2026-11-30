"""Controlled v0.7.2 experiment: noisy response context vs clean continuation.

Both arms start from the same local v0.7.1 best checkpoint, reset AdamW,
use identical training examples, labels, batches and learning rate. Only
candidate inputs receive occasional causal token substitutions. This is
a robustness objective, not full on-policy training or explicit grammar
instruction. No final test data or runtime word filters are used.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from papiti_lm.corpus import RESERVED
from scripts.train_papiti_foundation import (
    PROMPTS, atomic_state, digest, examples, key, load_split,
)
from scripts.eval_papiti_capacity import load_reference

ROOT = Path("artifacts/papiti_v070_data")
REFERENCE = Path("artifacts/papiti_v071_capacity/best.pt")
OUT = Path("artifacts/papiti_v072_robust")
SEED = 42
BATCH = 24
LR = 0.00015
RATE = 0.08


def corrupt_context(inputs, labels, rng, rate=RATE):
    """Replace input tokens using only earlier clean response tokens.

    Preserve prompt, sequence length, padding, special tokens and every
    target. Never sample future tokens. Return a new list and change count.
    """
    if len(inputs) != len(labels) or not 0 <= rate <= 1:
        raise ValueError("invalid sequence or rate")
    out = list(inputs)
    past = []
    changed = 0
    for i, token in enumerate(inputs):
        # Input i is the previous target (i-1) under causal shift.
        if i == 0 or labels[i-1] == -100 or token < RESERVED:
            continue
        if past and rng.random() < rate:
            alternative = rng.choice(past)
            if alternative != token:
                out[i] = alternative
                changed += 1
        past.append(token)
    return out, changed


def arm_train(args):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate, _evaluate
    from papiti_lm.model import save_checkpoint

    torch.manual_seed(SEED)
    rows, model, tok, meta = load_reference(args.data_dir, args.reference)
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    valid = load_split(args.data_dir, manifest, "valid")
    if {key(r["text"]) for r in rows} & {key(r["text"]) for r in valid}:
        raise ValueError("train/validation overlap")
    if model.config.d_model != 192:
        raise ValueError("reference must be width 192")
    # Bind both arms to exactly the same reference bytes and dataset.
    signature = {"reference_sha256": digest(args.reference),
                 "train": manifest["splits"]["train"]["sha256"],
                 "valid": manifest["splits"]["valid"]["sha256"],
                 "width": model.config.d_model, "seed": SEED, "batch": BATCH,
                 "lr": LR, "noise_rate": RATE if args.arm == "noisy" else 0.,
                 "arm": args.arm}
    torch.manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    out = args.output_dir / args.arm
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    best_file = out / "best.pt"
    first, best, best_epoch = 1, float("inf"), 0
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("resume settings mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        first, best, best_epoch = state["epoch"]+1, state["best"], state["best_epoch"]
    elif latest.exists() or best_file.exists():
        raise ValueError("existing run: use --resume or a new --output-dir")
    train = [tok.sequence(x, model.config.context) for x in examples(rows)]
    vals = {lang: [tok.sequence(x, model.config.context) for x in examples(valid)
                   if x.group == "foundation-" + lang] for lang in PROMPTS}
    chars = {lang: sum(len(r["text"])+1 for r in valid if r["lang"] == lang)
             for lang in PROMPTS}
    print(json.dumps({"experiment": "papiti_v072_robust_context", "arm": args.arm,
                      "reference_epoch": meta["epoch"], "first_epoch": first,
                      "train": len(train), "valid": len(valid),
                      "signature": signature, "test_untouched": True}), flush=True)
    for epoch in range(first, args.epochs+1):
        rng = random.Random(72000 + epoch)
        modified = []
        changes = 0
        for x, y in train:
            if args.arm == "noisy":
                x, n = corrupt_context(x, y, rng)
                changes += n
            modified.append((x, y))
        loader = DataLoader(modified, batch_size=BATCH, shuffle=True, collate_fn=_collate,
                            generator=torch.Generator().manual_seed(SEED+epoch))
        model.train()
        total, count = 0., 0
        for step, (x, y) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(x, y)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            n = int(y.ne(-100).sum())
            total += float(loss.detach()) * n
            count += n
            if step % 100 == 0:
                print(json.dumps({"arm": args.arm, "epoch": epoch, "step": step,
                                  "steps": len(loader), "train_nll": round(total/count, 5)}),
                      flush=True)
        metrics = {lang: _evaluate(model, seq, BATCH, chars[lang])
                   for lang, seq in vals.items()}
        score = sum(m["char_nll"] for m in metrics.values()) / 2
        print(json.dumps({"arm": args.arm, "epoch": epoch, "train_nll": round(total/count, 5),
                          "changed_input_tokens": changes, "supervised_tokens": count,
                          "validation": metrics, "macro_char_nll": score}), flush=True)
        metadata = dict(meta, version="v0.7.2-robust-context", arm=args.arm,
                        reference_epoch=meta["epoch"], epoch=epoch,
                        signature=signature, macro_char_nll=score,
                        initialization="v071_best_weights_reset_optimizer")
        # Keep every epoch for fixed-epoch comparisons, not only best-NLL.
        save_checkpoint(out / ("epoch_%02d.pt" % epoch), model, tok, metadata)
        if score < best:
            best, best_epoch = score, epoch
            save_checkpoint(best_file, model, tok, metadata)
        atomic_state(torch, latest, {"signature": signature, "epoch": epoch,
                     "best": best, "best_epoch": best_epoch,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "rng": torch.get_rng_state()})
    print(json.dumps({"arm": args.arm, "best_epoch": best_epoch,
                      "best_macro_char_nll": best, "checkpoint": str(best_file),
                      "test_untouched": True}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["clean", "noisy"], required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--data-dir", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--output-dir", type=Path, default=OUT)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not 1 <= a.epochs <= 20:
        p.error("epochs must be 1..20")
    arm_train(a)


if __name__ == "__main__":
    main()
