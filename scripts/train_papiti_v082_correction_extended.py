"""Extend v082 correction training to eight epochs without changing its signature.

The original module owns all dataset, model, optimizer, resume and evaluation
logic. Keeping its source unchanged allows existing epoch-one runs to resume.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts import train_papiti_v082_correction as core


def main():
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "compare"))
    p.add_argument("--arm", choices=core.ARMS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, default=8, choices=range(1, 9))
    p.add_argument("--epoch", type=int, default=8, choices=range(1, 9))
    p.add_argument("--data-dir", type=Path, default=core.ROOT)
    p.add_argument("--reference", type=Path, default=core.REFERENCE)
    p.add_argument("--v078-checkpoint", type=Path, default=core.prior.V078_START)
    p.add_argument("--v0792-checkpoint", type=Path, default=core.prior.START)
    p.add_argument("--v0793-checkpoint", type=Path, default=core.verbs.START)
    p.add_argument("--v0794-checkpoint", type=Path, default=core.prev.START)
    p.add_argument("--start-checkpoint", type=Path, default=core.START)
    p.add_argument("--output-dir", type=Path, default=core.OUT)
    p.add_argument("--prior-epoch3", type=Path, default=core.PRIOR_EPOCH3)
    p.add_argument("--approved", type=Path, default=None)
    p.set_defaults(per_language=2500, author_cap=.15, mine_per_language=128)
    a = p.parse_args()
    if a.mode == "train" and not a.arm:
        p.error("train requires --arm")
    if a.resume and a.mode != "train":
        p.error("--resume requires train")
    prepared = core.load_errors(a, core.prepare(a))
    if a.mode == "train":
        core.train(a, prepared)
    else:
        core.compare(a, prepared)


if __name__ == "__main__":
    main()
