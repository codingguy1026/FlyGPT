"""Phase 1 grammar pilot: positive grammatical examples + foundation replay.

Control repeats the same number of ordinary training examples. Both arms
start from v072 noisy best, use same optimizer, token corruption and batch
count. Grammar pairs in a separate lexical dev bank are scored, not trained.
No frozen test reads or runtime response changes.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from papiti_lm.corpus import Example
from papiti_lm.grammar_curriculum import eligible_pairs
from scripts.train_papiti_foundation import PROMPTS, atomic_state, digest, examples, key, load_split
from scripts.train_papiti_robust import ROOT, corrupt_context
from scripts.eval_papiti_capacity import load_reference

REFERENCE = Path("artifacts/papiti_v072_robust/noisy/best.pt")
OUT = Path("artifacts/papiti_v073_grammar")
SEED, BATCH, LR, NOISE = 42, 24, .0001, .08


def setup(args):
    import torch
    rows, model, tok, meta = load_reference(args.data_dir, args.reference)
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    valid = load_split(args.data_dir, manifest, "valid")
    known = {key(r["text"]) for r in rows}
    held = {key(r["text"]) for r in valid}
    if known & held:
        raise ValueError("foundation split overlap")
    if (model.config.d_model != 192 or meta.get("arm") != "noisy"
            or meta.get("version") != "v0.7.2-robust-context"):
        raise ValueError("expected v072 noisy checkpoint")
    # Remove exact overlaps with existing train and validation. Frozen test
    # remains unread; a final contamination audit is required before release.
    train = eligible_pairs(tok, "train", known | held)
    dev = eligible_pairs(tok, "dev", known | held |
                         {key(s) for p in train for s in (p.good, p.bad)})
    if {p.lang for p in train} != set(PROMPTS) or {p.lang for p in dev} != set(PROMPTS):
        raise ValueError("grammar coverage missing after tokenizer/overlap checks")
    return rows, valid, model, tok, meta, train, dev


def pair_scores(model, tok, pairs):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from torch.nn.functional import log_softmax
    seq = [tok.sequence(Example("grammar-" + p.family, PROMPTS[p.lang], s),
                        model.config.context) for p in pairs for s in (p.good, p.bad)]
    scores = []
    model.eval()
    with torch.inference_mode():
        for x, y in DataLoader(seq, batch_size=BATCH, collate_fn=_collate):
            mask = y.ne(-100)
            logp = log_softmax(model(x), dim=-1).gather(
                -1, y.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
            sums = logp.masked_fill(~mask, 0).sum(dim=1)
            scores.extend(zip(sums.tolist(), mask.sum(dim=1).tolist()))
    groups = {}
    for i, p in enumerate(pairs):
        good, ng = scores[2*i]
        bad, nb = scores[2*i+1]
        for label in (p.lang, p.lang + "/" + p.family):
            group = groups.setdefault(label, {"n": 0, "sum_wins": 0, "mean_wins": 0})
            group["n"] += 1
            group["sum_wins"] += int(good > bad)
            group["mean_wins"] += int(good/ng > bad/nb)
    for group in groups.values():
        group["mean_accuracy"] = group["mean_wins"]/group["n"]
        group["sum_accuracy"] = group["sum_wins"]/group["n"]
    return groups


def evaluate(model, tok, valid, dev):
    from papiti_lm.cli import _evaluate
    vals = examples(valid)
    metrics = {}
    for lang in PROMPTS:
        subset = [x for x in vals if x.group == "foundation-" + lang]
        metrics[lang] = _evaluate(model, [tok.sequence(x, model.config.context) for x in subset],
                                  BATCH, sum(len(x.assistant)+1 for x in subset))
    pairs = pair_scores(model, tok, dev)
    return {"validation": metrics,
            "macro_char_nll": sum(m["char_nll"] for m in metrics.values())/2,
            "grammar": pairs,
            "grammar_macro": sum(pairs[l]["mean_accuracy"] for l in PROMPTS)/2}


def train_arm(args):
    import torch
    from torch.utils.data import DataLoader
    from papiti_lm.cli import _collate
    from papiti_lm.model import save_checkpoint
    import hashlib
    torch.manual_seed(SEED)
    rows, valid, model, tok, meta, grammar, dev = setup(args)
    base = examples(rows)
    rng = random.Random(SEED)
    extra = []
    for lang in PROMPTS:
        n = sum(p.lang == lang for p in grammar)
        if args.arm == "grammar":
            extra.extend(Example("grammar-" + p.family, PROMPTS[lang], p.good)
                         for p in grammar if p.lang == lang)
        else:
            extra.extend(rng.sample([x for x in base if x.group == "foundation-" + lang], n))
    seq = [tok.sequence(x, model.config.context) for x in base + extra]
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    # Include actual ordered curriculum/dev and code hashes in signature.
    grammar_hash = hashlib.sha256(json.dumps(
        [[p.lang, p.family, p.good, p.bad] for p in grammar + dev],
        ensure_ascii=False).encode()).hexdigest()
    sig = {"reference_sha256": digest(args.reference), "arm": args.arm,
           "train": manifest["splits"]["train"]["sha256"],
           "valid": manifest["splits"]["valid"]["sha256"],
           "curriculum_sha256": grammar_hash, "script_sha256": digest(Path(__file__)),
           "seed": SEED, "batch": BATCH, "lr": LR, "noise_rate": NOISE,
           "width": model.config.d_model}
    out = args.output_dir / args.arm
    out.mkdir(parents=True, exist_ok=True)
    latest = out / "latest.pt"
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    torch.manual_seed(SEED)
    start = 1
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["signature"] != sig:
            raise ValueError("resume settings differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start = state["epoch"]+1
    elif latest.exists() or any(out.glob("epoch_*.pt")):
        raise ValueError("existing run, use --resume or new output")
    print(json.dumps({"arm": args.arm, "start_epoch": start, "replay": len(base),
                      "extra_examples": len(extra),
                      "grammar_train_by_family": dict(Counter(p.lang+"/"+p.family for p in grammar)),
                      "grammar_dev_by_family": dict(Counter(p.lang+"/"+p.family for p in dev)),
                      "signature": sig, "test_untouched": True}), flush=True)
    for epoch in range(start, args.epochs+1):
        noise_rng = random.Random(73000+epoch)
        modified = [(corrupt_context(x, y, noise_rng, NOISE)[0], y) for x,y in seq]
        loader = DataLoader(modified, batch_size=BATCH, shuffle=True, collate_fn=_collate,
                            generator=torch.Generator().manual_seed(SEED+epoch))
        model.train()
        total, count = 0., 0
        for step, (x, y) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(x, y)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            n = int(y.ne(-100).sum())
            total += float(loss.detach())*n
            count += n
            if step % 100 == 0:
                print(json.dumps({"arm": args.arm, "epoch": epoch, "step": step,
                                  "steps": len(loader), "train_nll": total/count}), flush=True)
        result = evaluate(model, tok, valid, dev)
        print(json.dumps({"arm": args.arm, "epoch": epoch, "train_nll": total/count,
                          **result}, ensure_ascii=False), flush=True)
        save_checkpoint(out / ("epoch_%02d.pt" % epoch), model, tok,
                        dict(meta, version="v0.7.3-grammar", arm=args.arm, epoch=epoch,
                             signature=sig, macro_char_nll=result["macro_char_nll"],
                             grammar_macro=result["grammar_macro"]))
        atomic_state(torch, latest, {"signature": sig, "epoch": epoch,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "rng": torch.get_rng_state()})
    print("Training finished:", out, flush=True)


def compare(args):
    from scripts.eval_papiti_robust import examine
    _, valid, model, tok, meta, grammar, dev = setup(args)
    baseline = evaluate(model, tok, valid, dev)
    paths = [("reference", args.reference)]
    if args.mode == "compare":
        paths += [(arm, args.output_dir/arm/("epoch_%02d.pt" % args.epoch))
                  for arm in ("replay", "grammar")]
    results = []
    common = None
    for name, path in paths:
        _, m, t, md = load_reference(args.data_dir, path)
        if name != "reference":
            sig = md["signature"]
            if (sig.get("reference_sha256") != digest(args.reference) or
                sig.get("arm") != name or md["epoch"] != args.epoch or
                (t.characters,t.merges) != (tok.characters,tok.merges)):
                raise ValueError("mismatched candidate")
            current = {k:v for k,v in sig.items() if k != "arm"}
            if common is not None and common != current:
                raise ValueError("arms not matched")
            common = current
        metrics = baseline if name == "reference" else evaluate(m,t,valid,dev)
        print(json.dumps({"model": name, **metrics}, ensure_ascii=False), flush=True)
        gen, _ = examine(args.data_dir, path, name)
        added_keys = {key(p.good) for p in grammar}
        for row in gen["records"]:
            row["matches_grammar_training_text"] = key(row["output"]) in added_keys
            row["copied_any_training_sentence"] = (row["copied_training_sentence"] or
                (name == "grammar" and row["matches_grammar_training_text"]))
        print(json.dumps({"model": name, "exact_training_copies_including_grammar":
                          sum(r["copied_any_training_sentence"] for r in gen["records"])},
                         ensure_ascii=False), flush=True)
        results.append({"model":name, "metrics":metrics, "generation":gen})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / ("baseline.json" if args.mode == "baseline" else
                               "compare_epoch_%02d.json" % args.epoch)
    report.write_text(json.dumps({"results":results, "test_untouched":True,
                                   "human_review_required":True},
                                  ensure_ascii=False, indent=2)+"\n",encoding="utf-8")
    print("Report saved:",report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train","baseline","compare"])
    p.add_argument("--arm", choices=["replay","grammar"])
    p.add_argument("--data-dir",type=Path,default=ROOT)
    p.add_argument("--reference",type=Path,default=REFERENCE)
    p.add_argument("--output-dir",type=Path,default=OUT)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--epoch",type=int,default=3)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.epochs<=10 or not 1<=a.epoch<=10:
        p.error("epochs and epoch must be 1..10")
    if a.mode=="train":
        if not a.arm:
            p.error("train requires --arm")
        train_arm(a)
    else:
        compare(a)


if __name__=="__main__":
    main()
