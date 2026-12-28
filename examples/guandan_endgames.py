"""Solve endgames from self-play and save them for analysis. Every solution carries an exact certificate."""

import argparse
import time
from pathlib import Path

import guandan_engine as engine
import numpy as np

from guandan_rl.agents import DMCAgent
from guandan_rl.training.search_trainer import to_engine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="the first one plays the hands; all are checked")
    parser.add_argument("--out", default="models/endgames.npz")
    parser.add_argument("--hands", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-cards", type=int, default=16, help="cards left in all hands together")
    parser.add_argument("--max-nodes", type=int, default=100_000)
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--target", type=float, default=0.01, help="stop once nobody can gain more levels than this")
    parser.add_argument("--uniform", action="store_true", help="ignore what earlier plays say about hidden cards")
    args = parser.parse_args()
    nets = [to_engine(DMCAgent.load(p).net) for p in args.checkpoints]
    start = time.time()
    data = engine.solve_endgames(
        nets[0], args.hands, args.seed, threads=args.threads, max_total=args.max_cards, max_nodes=args.max_nodes,
        rounds=args.rounds, target=args.target, chunk=5, others=nets[1:],
        beliefs=not args.uniform,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    proofs = data["proofs"]
    print(f"solved {len(proofs)} endgames, skipped {data['skipped']} hands, {time.time() - start:.0f}s")
    given, expected = data["calibration"].mean(axis=0)
    print(f"beliefs give the real deal {given:.3f} on average (calibrated beliefs would give {expected:.3f})")
    for name, x in zip(["equilibrium", "equilibrium without mixing", *args.checkpoints], proofs.transpose(1, 0, 2), strict=True):
        gain = x[:, 1:5].max(axis=1)
        print(
            f"{name}: best single-player gain mean {gain.mean():.4f}, 95% below {np.quantile(gain, 0.95):.4f}, "
            f"largest {gain.max():.4f}; team bounds {(x[:, 6] - x[:, 5]).mean():.4f} apart"
        )


if __name__ == "__main__":
    main()
