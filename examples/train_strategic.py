"""Train a fast network by copying the search player, optionally followed by self-play.

Self-play is off by default: 1.2M steps at lr 1e-4 or 4e-5 made the copied network weaker
against greedy players (61% -> 53-54% wins).

Usage:
  python examples/make_search_games.py --games 1700 --seed 1 --out data/s1.npz   # repeat per core
  python examples/train_strategic.py --data data/s*.npz --run-name strategic

Writes models/<run>/cloned.zip and models/<run>/final.zip (same, unless --ppo-steps is set).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bigtwo_rl.training.self_play_callback import SimpleSelfPlayCallback
from bigtwo_rl.training.trainer import Trainer

try:
    from examples.train_checkpoint_gated import build_model
except ModuleNotFoundError:
    from train_checkpoint_gated import build_model


def clone(model, files: list[Path], epochs: int, lr: float, batch: int = 1024) -> None:
    """Fit policy to the search player's move weights and value to the game result."""
    parts = [np.load(f) for f in files]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("obs", "masks", "probs", "values")}
    n = len(data["obs"])
    held = max(1, n // 20)  # contiguous tail, so held-out games are not split across sets
    policy = model.policy
    params = list(policy.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = epochs * ((n - held) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, steps))
    rng = np.random.default_rng(0)

    def loss_on(idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = torch.as_tensor(data["obs"][idx], dtype=torch.float32, device=model.device)
        mask = torch.as_tensor(np.unpackbits(data["masks"][idx], axis=1)[:, :1365].astype(bool), device=model.device)
        target = torch.as_tensor(data["probs"][idx], dtype=torch.float32, device=model.device)
        value = torch.as_tensor(data["values"][idx], device=model.device)
        pi, vf = policy.mlp_extractor(policy.extract_features(obs))
        logits = policy.action_net(pi).masked_fill(~mask, -1e9)
        ce = -(target * F.log_softmax(logits, dim=1)).sum(1).mean()
        mse = F.mse_loss(policy.value_net(vf).flatten(), value)
        agree = (logits.argmax(1) == target.argmax(1)).float().mean()
        return ce, mse, agree

    for epoch in range(epochs):
        policy.set_training_mode(True)
        order = rng.permutation(n - held)
        for i in range(0, len(order) - batch + 1, batch):
            ce, mse, _ = loss_on(order[i : i + batch])
            opt.zero_grad()
            (ce + 0.5 * mse).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        policy.set_training_mode(False)
        with torch.no_grad():
            ce, mse, agree = loss_on(np.arange(n - held, n))
        print(f"epoch {epoch + 1}: held-out loss {ce:.3f}  value mse {mse:.3f}  agrees with search {agree:.1%}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="*", default=[])
    parser.add_argument("--run-name", default="strategic")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--clone-lr", type=float, default=2e-3)
    parser.add_argument("--ppo-steps", type=int, default=0)
    parser.add_argument("--ppo-lr", type=float, default=1e-4)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, help="policy weights (.zip) to start PPO from instead of cloning")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path("models") / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        n_envs=args.n_envs, learning_rate=args.ppo_lr, gamma=0.995, n_steps=128, batch_size=1024, n_epochs=4,
        ent_coef=0.005, clip_range=0.15, policy_net_arch={"pi": [args.hidden] * 2, "vf": [args.hidden] * 2},
    )
    model = build_model(trainer, Path("logs") / args.run_name)
    if args.resume:
        model.set_parameters(str(args.resume), exact_match=False)
    elif args.data:
        clone(model, args.data, args.epochs, args.clone_lr)
        model.save(out / "cloned")
    if args.ppo_steps:
        start = time.time()
        model.learn(args.ppo_steps, callback=SimpleSelfPlayCallback())
        print(f"self-play: {args.ppo_steps} steps in {time.time() - start:.0f}s", flush=True)
    model.save(out / "final")


if __name__ == "__main__":
    main()
