"""Run matched entropy-regularization experiments on the v082 context arm."""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts import train_papiti_v082_correction as core


def main():
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train",))
    p.add_argument("--math-arm", choices=("A", "B", "C"), required=True)
    p.set_defaults(arm="context")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, default=3, choices=range(1, 9))
    p.add_argument("--epoch", type=int, default=8, choices=range(1, 9))
    p.add_argument("--data-dir", type=Path, default=core.ROOT)
    p.add_argument("--reference", type=Path, default=core.REFERENCE)
    p.add_argument("--v078-checkpoint", type=Path, default=core.prior.V078_START)
    p.add_argument("--v0792-checkpoint", type=Path, default=core.prior.START)
    p.add_argument("--v0793-checkpoint", type=Path, default=core.verbs.START)
    p.add_argument("--v0794-checkpoint", type=Path, default=core.prev.START)
    p.add_argument("--start-checkpoint", type=Path, default=core.START)
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/papiti_math"))
    p.add_argument("--prior-epoch3", type=Path, default=core.PRIOR_EPOCH3)
    p.add_argument("--approved", type=Path, default=None)
    p.set_defaults(per_language=2500, author_cap=.15, mine_per_language=128)
    a = p.parse_args()
    if a.mode == "train" and not a.arm:
        p.error("train requires --arm")
    if a.resume and a.mode != "train":
        p.error("--resume requires train")
    a.entropy_weight = {"A": 0.0, "B": 0.01, "C": 0.03}[a.math_arm]
    a.output_dir = a.output_dir / a.math_arm
    prepared = core.prepare(a)
    a.error_tokens, a.error_pairs = [], []
    core.train(a, prepared)


if __name__ == "__main__":
    main()
