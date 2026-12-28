"""Log self-play decisions for strategy analysis: every kind of move tried and played to the end.

Writes one .npz per batch, so a long run can be stopped at any time. Analyse them with guandan_charts.py.
"""

import argparse
import time
from pathlib import Path

import guandan_engine as engine
import numpy as np

from guandan_rl.agents import DMCAgent
from guandan_rl.training.search_trainer import to_engine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path, help="directory for the batches")
    parser.add_argument("--hands", type=int, default=100_000)
    parser.add_argument("--batch", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1, help="batch n uses seed * 100000 + n")
    parser.add_argument("--label-prob", type=float, default=0.1, help="share of decisions studied")
    parser.add_argument("--tau", type=float, default=0.5, help="temperature of play and of the logged frequencies")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    nets, start = to_engine(DMCAgent.load(args.model).net), time.time()
    for n in range(args.hands // args.batch):
        path = args.out / f"{args.seed}_{n:04d}.npz"
        if path.exists():
            continue
        log = engine.study_play(
            nets, args.batch, args.seed * 100_000 + n, threads=args.threads, label_prob=args.label_prob, tau=args.tau
        )
        partial = path.with_suffix(".tmp")
        with partial.open("wb") as file:
            np.savez_compressed(file, **log)
        partial.rename(path)
        print(f"{path.name}: {len(log['index']):,} playouts, {(time.time() - start) / 60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
