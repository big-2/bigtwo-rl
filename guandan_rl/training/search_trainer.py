"""Search-guided self-play (the AlphaZero idea, adapted to hidden cards), on the Rust engine.

AlphaZero improves a network by searching from each position and training on what the
search found. Plain tree search is unsound here, because it would let players act on cards
they cannot see. Instead:

1. all four seats play with the current playing network;
2. at sampled decisions the best few moves (plus a random one) are each tried in the *real*
   deal, played on for ``depth`` decisions by the current network, and then scored by a value
   network that sees every hand (used only in training);
3. the playing network, which sees only its own cards, shifts probability towards the moves that
   scored better. Averaged over deals this weights hidden hands correctly, without estimating beliefs.

Compared with learning from final results alone, each decision gets several labels instead of
one, and moves are compared on the same deal, so card luck cancels.
"""

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from ..agents.dmc import DMCAgent
from ..agents.fast import FastQNetwork, ValueNetwork, suit_order_full
from ..core.cards import HEARTS
from ..core.features import ACTION_DIM, SUIT_PERMUTATIONS

try:
    import guandan_engine as engine
except ImportError as error:
    raise ImportError("Build the engine first: cd guandan_rs && maturin develop --release") from error

FULL_ORDERS = [suit_order_full(s) for s in permutations(range(4)) if s[HEARTS] == HEARTS]


@dataclass
class SearchConfig:
    """Training settings."""

    run_name: str = "guandan_search"
    save_dir: str = "models"
    minutes: float = 60.0
    threads: int = 4
    hidden: int = 768
    width: int = 256
    head: int = 64
    value_hidden: int = 512
    teacher: str = ""  # checkpoint to imitate first
    teacher_minutes: float = 3.0
    init_from: str = ""  # continue from a checkpoint of this trainer
    plans: bool = True  # tell the networks how few plays each option leaves
    opponent: str = ""  # train only to beat this fixed checkpoint (measures how exploitable it is)
    benchmark: str = ""  # checkpoint to measure against; selects best.pt
    hands_per_iteration: int = 2048
    label_prob: float = 0.12
    value_prob: float = 0.25
    top_k: int = 4
    extra: int = 1
    depth: int = 8  # negative = play every look-ahead to the end
    tau: float = 0.02  # softmax temperature applied to Q-values (1 = 3 levels); logits are used as they are
    eps: float = 0.01
    replay_iterations: int = 12
    passes: float = 1.5  # times each sample is used, in expectation
    value_passes: float = 1.5
    batch_size: int = 1024
    objective: str = "policy"  # "policy": improve move probabilities; "q": regress on look-ahead values
    entropy: float = 0.01  # "policy": value (1 = 3 levels) traded for one nat of randomness
    kl_weight: float = 0.02  # "policy": cost of moving away from the policy that made the data
    advantage_weight: float = 4.0  # "q": weight on differences between moves
    learning_rate: float = 3e-4
    final_lr_fraction: float = 0.05
    ema_decay: float = 0.995
    eval_every_minutes: float = 5.0
    eval_deals: int = 10_000
    seed: int = 0


def to_engine(policy: torch.nn.Module, value: torch.nn.Module | None = None):
    """Copy networks into the engine."""
    nets = [{k: v.numpy() for k, v in n.state_dict().items()} for n in (policy, value) if n is not None]
    return engine.Nets(*nets)


def summary(margins: np.ndarray) -> dict[str, float]:
    """Win rate and levels per hand from ``engine.evaluate`` output (duplicate deals)."""
    return {
        "win_rate": float((margins > 0).mean()),
        "avg_levels": float(margins.mean()),
        "avg_levels_stderr": float(margins.mean(axis=1).std(ddof=1) / math.sqrt(len(margins))),
        "hands": int(margins.size),
    }


def q_loss(q: torch.Tensor, target: torch.Tensor, index: torch.Tensor, states: int, weight: float) -> torch.Tensor:
    """Squared error split into each state's average and the differences between its moves.

    Candidates share one deal, so their differences are far less noisy than their average.
    """
    error = q - target
    count = torch.zeros(states).index_add_(0, index, torch.ones_like(error))
    mean = torch.zeros(states).index_add_(0, index, error) / count
    return mean.square().mean() + weight * (error - mean[index]).square().mean()


def policy_loss(
    logits: torch.Tensor, old: torch.Tensor, target: torch.Tensor, index: torch.Tensor, states: int,
    entropy: float, kl_weight: float,
) -> torch.Tensor:
    """Raise the expected look-ahead value over each state's candidate moves.

    The loss is linear in the noisy ``target``, so its gradient is unbiased however noisy the
    look-ahead is and whatever cards were hidden.
    """
    def log_softmax(x: torch.Tensor) -> torch.Tensor:
        top = torch.full((states,), -torch.inf).scatter_reduce_(0, index, x.detach(), "amax")
        x = x - top[index]
        return x - torch.zeros(states).index_add_(0, index, x.exp()).log()[index]

    log_p, log_old = log_softmax(logits), log_softmax(old)
    p, p_old = log_p.exp(), log_old.exp()
    baseline = torch.zeros(states).index_add_(0, index, p_old * target)
    value = p * (target - baseline[index])
    return (-value + entropy * p * log_p + kl_weight * p_old * (log_old - log_p)).sum() / states


class Window:
    """Recent iterations of samples. ``rows`` arrays have one row per state; actions are grouped by state."""

    def __init__(self, size: int):
        self.size = size
        self.parts: list[dict[str, np.ndarray]] = []

    def add(self, data: dict[str, np.ndarray], target: str) -> int:
        """Store one iteration and return its number of states."""
        ends = np.cumsum(np.bincount(data["index"], minlength=len(data["states"])))
        self.parts.append({
            "states": data["states"], "actions": data["actions"], "targets": data[target], "old": data["q"],
            "ends": ends, "full": data["full"], "outcomes": data["outcomes"],
        })
        self.parts = self.parts[-self.size :]
        return len(ends)

    def policy_batch(self, rng: np.random.Generator, n: int) -> tuple[torch.Tensor, ...]:
        """Sample ``n`` states with all their labelled actions, with suits relabelled at random."""
        sizes = np.array([len(p["ends"]) for p in self.parts])
        out: list[list[np.ndarray]] = [[], [], [], [], []]
        for part, k in zip(self.parts, rng.multinomial(n, sizes / sizes.sum()), strict=True):
            rows = rng.integers(len(part["ends"]), size=k)
            stop = part["ends"][rows]
            counts = stop - np.where(rows > 0, part["ends"][rows - 1], 0)
            offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
            picks = np.repeat(stop - counts, counts) + offsets
            columns = part["states"][rows], part["actions"][picks], part["targets"][picks], part["old"][picks], counts
            for store, x in zip(out, columns, strict=True):
                store.append(x)
        states, actions, targets, old, counts = (torch.from_numpy(np.concatenate(x)) for x in out)
        state_order, action_order = SUIT_PERMUTATIONS[rng.integers(len(SUIT_PERMUTATIONS))]
        # Plan columns follow the card columns and do not depend on suits.
        columns = torch.cat([torch.from_numpy(action_order), torch.arange(len(action_order), actions.shape[1])])
        return (
            states[:, torch.from_numpy(state_order)], actions[:, columns], targets, old,
            torch.repeat_interleave(torch.arange(n), counts),
        )

    def value_batch(self, rng: np.random.Generator, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``n`` fully visible positions and their hand results."""
        sizes = np.array([len(p["full"]) for p in self.parts])
        full, outcomes = [], []
        for part, k in zip(self.parts, rng.multinomial(n, sizes / sizes.sum()), strict=True):
            rows = rng.integers(len(part["full"]), size=k)
            full.append(part["full"][rows])
            outcomes.append(part["outcomes"][rows])
        order = FULL_ORDERS[rng.integers(len(FULL_ORDERS))]
        return torch.from_numpy(np.concatenate(full))[:, order[: full[0].shape[1]]], torch.from_numpy(np.concatenate(outcomes))


class SearchTrainer:
    """Alternates engine self-play with training on its look-ahead labels."""

    def __init__(self, config: SearchConfig):
        self.config = config
        torch.manual_seed(config.seed)
        torch.set_num_threads(config.threads)
        self.rng = np.random.default_rng(config.seed)
        self.imitating = bool(config.teacher and not config.init_from)
        self.policy = FastQNetwork(config.hidden, config.width, config.head)
        self.value = ValueNetwork(config.value_hidden)
        if config.init_from:
            data = torch.load(config.init_from, weights_only=True)
            self.policy = FastQNetwork(**data["fast"])
            self.policy.load_state_dict(data["model"])
            self.value = ValueNetwork(**data["value_config"])
            self.value.load_state_dict(data["value"])
        self._prepare(plans=config.plans and not self.imitating)
        self.opponent = to_engine(DMCAgent.load(config.opponent).net) if config.opponent else None
        self.benchmark = to_engine(DMCAgent.load(config.benchmark).net) if config.benchmark else None
        self.run_dir = Path(config.save_dir) / config.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []

    def _prepare(self, plans: bool) -> None:
        """Set up averaging and optimisers, after adding the plan inputs if wanted."""
        self.nets = (self.policy, self.value)
        if plans:
            for net in self.nets:
                net.add_plans()
        self.averages = tuple(copy.deepcopy(n).eval() for n in self.nets)
        self.optimizers = [torch.optim.Adam(n.parameters(), lr=self.config.learning_rate, fused=True) for n in self.nets]

    def save(self, name: str) -> Path:
        """Write a checkpoint loadable by ``DMCAgent.load``."""
        path = self.run_dir / f"{name}.pt"
        policy, value = self.averages
        torch.save({
            "model": policy.state_dict(), "fast": policy.config,
            "value": value.state_dict(), "value_config": value.config,
        }, path)
        return path

    def _step(self, which: int, loss: torch.Tensor) -> None:
        self.optimizers[which].zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.nets[which].parameters(), 5.0)
        self.optimizers[which].step()
        with torch.no_grad():
            torch._foreach_lerp_(  # noqa: SLF001
                list(self.averages[which].parameters()), list(self.nets[which].parameters()), 1 - self.config.ema_decay
            )

    def loss(self, q, old, targets, index, states: int, objective: str) -> torch.Tensor:  # noqa: ANN001
        """Loss of the playing network."""
        cfg = self.config
        if objective == "policy":
            return policy_loss(q, old, targets, index, states, cfg.entropy, cfg.kl_weight)
        return q_loss(q, targets, index, states, cfg.advantage_weight)

    def update(self, window: Window, new_states: int, new_values: int, objective: str) -> dict[str, float]:
        """Train both networks in proportion to the new data; return mean losses."""
        cfg, losses = self.config, {"q_loss": [], "value_loss": []}
        for _ in range(max(1, round(new_states * cfg.passes / cfg.batch_size))):
            states, actions, targets, old, index = window.policy_batch(self.rng, cfg.batch_size)
            with torch.autocast("cpu", torch.bfloat16):
                q = self.policy(states, actions, index)
            loss = self.loss(q.float(), old, targets, index, len(states), objective)
            self._step(0, loss)
            losses["q_loss"].append(loss.item())
        for _ in range(round(new_values * cfg.value_passes / cfg.batch_size)):
            full, outcomes = window.value_batch(self.rng, cfg.batch_size)
            with torch.autocast("cpu", torch.bfloat16):
                v = self.value(full)
            loss = torch.nn.functional.mse_loss(v.float(), outcomes)
            self._step(1, loss)
            losses["value_loss"].append(loss.item())
        return {k: float(np.mean(v)) for k, v in losses.items() if v}

    @torch.no_grad()
    def fresh_losses(self, data: dict[str, np.ndarray]) -> dict[str, float]:
        """Losses on data not trained on yet; much above the training losses means overfitting."""
        out = {"fresh_value_loss": 0.0}
        n = min(8192, len(data["full"]))
        if n:
            v = self.averages[1](torch.from_numpy(data["full"][:n]))
            out["fresh_value_loss"] = torch.nn.functional.mse_loss(v, torch.from_numpy(data["outcomes"][:n])).item()
        if len(data["targets"]):
            index = torch.from_numpy(data["index"])
            q, target = torch.from_numpy(data["q"]), torch.from_numpy(data["targets"])
            loss = self.loss(q, q, target, index, len(data["states"]), self.config.objective)
            out["fresh_q_loss"] = loss.item()
        return out

    def generate(self, nets, **overrides) -> dict[str, np.ndarray]:
        """Run one iteration of self-play in the engine."""
        cfg = self.config
        tau = 1.0 if cfg.objective == "policy" else cfg.tau
        settings = {
            "threads": cfg.threads, "top_k": cfg.top_k, "extra": cfg.extra, "label_prob": cfg.label_prob,
            "depth": None if cfg.depth < 0 else cfg.depth, "value_prob": cfg.value_prob, "tau": tau,
            "look_tau": tau, "eps": cfg.eps, "opponent": self.opponent, **overrides,
        }
        return engine.self_play(nets, cfg.hands_per_iteration, int(self.rng.integers(2**62)), **settings)

    def imitate(self, start: float) -> None:
        """Copy the teacher's Q-values, and fit the value network to the teacher's results."""
        cfg = self.config
        teacher = to_engine(DMCAgent.load(cfg.teacher).net)
        window = Window(cfg.replay_iterations)
        while time.time() - start < cfg.teacher_minutes * 60:
            data = self.generate(teacher, repeats=0, tau=cfg.tau, top_k=12, extra=4, label_prob=0.5, eps=0.05)
            data["actions"] = data["actions"][:, :ACTION_DIM]
            losses = self.update(window, window.add(data, "q"), len(data["full"]), "q")
        if cfg.objective == "policy":  # turn values into logits: softmax(q / tau)
            with torch.no_grad():
                for net in (self.nets[0], self.averages[0]):
                    net.head[-1].weight /= cfg.tau
                    net.head[-1].bias /= cfg.tau
        print("imitated teacher:", {k: round(v, 4) for k, v in {**losses, **self.fresh_losses(data)}.items()}, flush=True)

    def evaluate(self) -> dict[str, float]:
        """Play the benchmark on fixed duplicate deals."""
        cfg = self.config
        player = to_engine(self.averages[0])
        return summary(engine.evaluate(player, self.benchmark or player, cfg.eval_deals, 10_000, threads=cfg.threads))

    def train(self) -> Path:
        """Train for the configured time and return the best checkpoint."""
        cfg = self.config
        (self.run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        start = time.time()
        if self.imitating:
            self.imitate(start)  # from data without the plan inputs, which are added afterwards
            for net, average in zip(self.nets, self.averages, strict=True):
                net.load_state_dict(average.state_dict())
            self._prepare(cfg.plans)
        window, best = Window(cfg.replay_iterations), -float("inf")
        begin = last_eval = time.time()
        hands = labels = iteration = 0
        clock = {"play": 0.0, "learn": 0.0}
        while True:
            progress = min(1.0, (time.time() - begin) / max(1e-9, start + cfg.minutes * 60 - begin))
            scale = cfg.final_lr_fraction + (1 - cfg.final_lr_fraction) * 0.5 * (1 + math.cos(math.pi * progress))
            for optimizer in self.optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = cfg.learning_rate * scale
            tick = time.time()
            data = self.generate(to_engine(*self.averages))
            clock["play"] += time.time() - tick
            tick = time.time()
            fresh = self.fresh_losses(data)
            losses = self.update(window, window.add(data, "targets"), len(data["full"]), cfg.objective)
            clock["learn"] += time.time() - tick
            hands += cfg.hands_per_iteration
            labels += len(data["targets"])
            iteration += 1
            finished = time.time() - start >= cfg.minutes * 60
            if finished or iteration == 1 or time.time() - last_eval >= cfg.eval_every_minutes * 60:
                result = self.evaluate()
                last_eval = time.time()
                self.history.append({
                    "minutes": round((last_eval - start) / 60, 1), "iteration": iteration, "hands": hands,
                    "labels": labels, "seconds": {k: round(v) for k, v in clock.items()}, **losses, **fresh, "eval": result,
                })
                (self.run_dir / "metrics.json").write_text(json.dumps(self.history, indent=2))
                shown = "  ".join(f"{k} {v:.4f}" for k, v in {**losses, **fresh}.items())
                print(
                    f"[{self.history[-1]['minutes']:6.1f}m] hands {hands:,} labels {labels:,} "
                    f"(play {clock['play']:.0f}s, learn {clock['learn']:.0f}s) | {shown} | "
                    f"win {result['win_rate']:.3f} lvl {result['avg_levels']:+.3f} ±{result['avg_levels_stderr']:.3f}",
                    flush=True,
                )
                self.save("latest")
                if result["avg_levels"] > best:
                    best = result["avg_levels"]
                    self.save("best")
            if finished:
                return self.run_dir / "best.pt"
