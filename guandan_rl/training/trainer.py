"""Deep Monte Carlo self-play training.

All four seats share one network. Each decision is regressed towards the final
reward of the acting player's *team*, so cooperation (passing to partner,
feeding them, sacrificing bombs) is learned without shaping rewards.
"""

import copy
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..agents.dmc import DMCAgent, QNetwork, greedy_choices
from ..agents.scripted import GreedyAgent, HeuristicAgent, RandomAgent
from ..core.features import SUIT_PERMUTATIONS, encode_actions, encode_state
from ..core.game import team_of
from ..core.match import GuandanMatch, Score
from .evaluate import evaluate_hands
from .rewards import REWARDS

Batch = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass
class TrainConfig:
    """Training settings."""

    run_name: str = "guandan"
    save_dir: str = "models"
    mode: str = "hands"  # "hands": independent hands; "matches": full matches with score context
    reward: str = "levels"  # "levels" or "equity"
    minutes: float = 60.0
    workers: int = 4
    envs_per_worker: int = 32
    decisions_per_worker: int = 6000  # per iteration
    hidden: int = 512
    learning_rate: float = 1e-4
    batch_size: int = 1024
    # Every decision in a hand shares one target, so reusing data heavily makes the
    # network memorise hands. Compare "loss" with "fresh_loss" in the metrics.
    replay_iterations: int = 20  # iterations of data kept for replay
    updates_per_sample: float = 1.0
    ema_decay: float = 0.99  # averaged weights are used for play, evaluation and checkpoints
    epsilon_start: float = 0.1
    epsilon_end: float = 0.01
    eval_every_minutes: float = 5.0
    eval_deals: int = 200
    seed: int = 0
    device: str = "auto"
    init_from: str | None = None
    benchmark: str | None = None  # checkpoint to evaluate against; also selects best.pt
    final_lr_fraction: float = 0.1  # learning rate decays linearly to this fraction


class SelfPlay:
    """Plays many matches in parallel and returns finished-hand training samples."""

    def __init__(self, net: QNetwork, n_envs: int, reward: str, seed, mode: str = "hands"):
        self.net = net.eval()
        self.rng = np.random.default_rng(seed)
        self.mode = mode
        self.reward = REWARDS[reward]()
        self.matches = [self._new_match() for _ in range(n_envs)]
        self.pending: list[list[tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in range(n_envs)]
        self.hands_played = 0

    def _new_match(self) -> GuandanMatch:
        if self.mode == "hands":
            level = int(self.rng.integers(13))
            match = GuandanMatch(self.rng, Score((level, level)))
            if self.rng.random() < 0.5:  # half the hands follow a tribute exchange
                match.previous_order = [int(p) for p in self.rng.permutation(4)]
            match.start_hand()
            return match
        # Random starting scores cover all levels evenly; tribute applies from the second hand.
        levels = tuple(int(x) for x in self.rng.integers(13, size=2))
        match = GuandanMatch(self.rng, Score(levels, int(self.rng.integers(2))))
        match.start_hand()
        return match

    def collect(self, min_decisions: int, epsilon: float) -> Batch:
        """Play until at least ``min_decisions`` samples come from finished hands."""
        states, actions, returns = [], [], []
        while len(returns) < min_decisions:
            batch = []
            for i, match in enumerate(self.matches):
                game = match.hand
                # Forced moves carry no decision, so play straight through them.
                while not game.done and len(game.legal_moves()) == 1:
                    game.step(game.legal_moves()[0])
                if game.done:
                    self._finish(i, states, actions, returns)
                    continue
                batch.append((i, encode_state(game, match.score), encode_actions(game, game.legal_moves())))
            if not batch:
                continue
            picks = greedy_choices(self.net, [b[1] for b in batch], [b[2] for b in batch])
            explore = self.rng.random(len(batch)) < epsilon
            for (i, state, action), pick, random in zip(batch, picks, explore, strict=True):
                game = self.matches[i].hand
                choice = int(self.rng.integers(len(action))) if random else pick
                self.pending[i].append((team_of(game.current_player), state, action[choice].copy()))
                game.step(game.legal_moves()[choice])
        return np.stack(states), np.stack(actions), np.array(returns, dtype=np.float32)

    def _finish(self, i: int, states: list, actions: list, returns: list) -> None:
        match = self.matches[i]
        score = match.score
        rewards = self.reward.team_rewards(score, *match.finish_hand())
        for team, state, action in self.pending[i]:
            states.append(state)
            actions.append(action)
            returns.append(rewards[team])
        self.pending[i] = []
        self.hands_played += 1
        if self.mode == "matches" and match.winner is None:
            match.start_hand()
        else:
            self.matches[i] = self._new_match()


def _worker(conn, hidden: int, n_envs: int, reward: str, seed, mode: str) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    net = QNetwork(hidden)
    runner = SelfPlay(net, n_envs, reward, seed, mode)
    while (task := conn.recv()) is not None:
        weights, decisions, epsilon = task
        net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        before = runner.hands_played
        conn.send((runner.collect(decisions, epsilon), runner.hands_played - before))


class Trainer:
    """Alternates parallel self-play with regression on a small replay window."""

    def __init__(self, config: TrainConfig):
        self.config = config
        torch.manual_seed(config.seed)
        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.net = DMCAgent.load(config.init_from).net if config.init_from else QNetwork(config.hidden)
        self.net.to(self.device)
        self.average = copy.deepcopy(self.net).eval()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=config.learning_rate)
        self.benchmark = DMCAgent.load(config.benchmark, str(self.device)) if config.benchmark else None
        if self.benchmark:
            self.benchmark.name = "benchmark"
        self.rng = np.random.default_rng(config.seed)
        self.replay: list[Batch] = []
        self.run_dir = Path(config.save_dir) / config.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []

    def save(self, name: str) -> Path:
        """Write a checkpoint loadable by ``DMCAgent.load``."""
        path = self.run_dir / f"{name}.pt"
        model = {k: v.cpu() for k, v in self.average.state_dict().items()}
        torch.save({"model": model, "hidden": self.net.hidden}, path)
        return path

    @torch.no_grad()
    def fresh_loss(self, batch: Batch, limit: int = 8192) -> float:
        """Loss on hands not yet trained on; well above the training loss means overfitting."""
        idx = self.rng.integers(len(batch[2]), size=min(limit, len(batch[2])))
        states, actions, targets = (torch.from_numpy(x[idx]).to(self.device) for x in batch)
        return torch.nn.functional.mse_loss(self.average(states, actions), targets).item()

    def update(self, new_samples: int) -> float:
        """Run gradient steps on the replay window and return the mean loss."""
        cfg = self.config
        self.net.train()
        sizes = np.array([len(b[2]) for b in self.replay])
        losses = []
        for _ in range(max(1, int(new_samples * cfg.updates_per_sample / cfg.batch_size))):
            parts = []
            for batch, n in zip(self.replay, self.rng.multinomial(cfg.batch_size, sizes / sizes.sum()), strict=True):
                idx = self.rng.integers(len(batch[2]), size=n)
                parts.append(tuple(x[idx] for x in batch))
            state_order, action_order = SUIT_PERMUTATIONS[self.rng.integers(len(SUIT_PERMUTATIONS))]
            states, actions, targets = (
                torch.from_numpy(np.concatenate(x)).to(self.device) for x in zip(*parts, strict=True)
            )
            states, actions = states[:, state_order], actions[:, action_order]
            loss = torch.nn.functional.mse_loss(self.net(states, actions), targets)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
            self.optimizer.step()
            losses.append(loss.item())
            with torch.no_grad():
                for average, current in zip(self.average.parameters(), self.net.parameters(), strict=True):
                    average.lerp_(current, 1 - cfg.ema_decay)
        self.net.eval()
        return float(np.mean(losses))

    def evaluate(self) -> dict[str, dict[str, float]]:
        """Evaluate against each scripted baseline on fixed deals."""
        agent = DMCAgent(self.average)
        opponents = (RandomAgent(self.config.seed), GreedyAgent(), HeuristicAgent())
        if self.benchmark:
            opponents = (*opponents[1:], self.benchmark)
        # Fixed evaluation seed so checkpoints are compared on the same cards.
        return {o.name: evaluate_hands(agent, o, self.config.eval_deals, seed=10_000) for o in opponents}

    def train(self) -> Path:
        """Train for the configured time and return the best checkpoint (by benchmark, else heuristic)."""
        cfg = self.config
        (self.run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        ctx = mp.get_context("spawn")
        workers = []
        for w in range(cfg.workers):
            conn, child = ctx.Pipe()
            args = (child, self.net.hidden, cfg.envs_per_worker, cfg.reward, (cfg.seed, w), cfg.mode)
            process = ctx.Process(target=_worker, args=args, daemon=True)
            process.start()
            child.close()
            workers.append((process, conn))

        start = last_eval = time.time()
        best, hands, samples, iteration = -float("inf"), 0, 0, 0
        try:
            while True:
                progress = min(1.0, (time.time() - start) / (cfg.minutes * 60))
                epsilon = cfg.epsilon_start + (cfg.epsilon_end - cfg.epsilon_start) * min(1.0, 2 * progress)
                for group in self.optimizer.param_groups:
                    group["lr"] = cfg.learning_rate * (1 - (1 - cfg.final_lr_fraction) * progress)
                weights = {k: v.cpu().numpy() for k, v in self.average.state_dict().items()}
                for _, conn in workers:
                    conn.send((weights, cfg.decisions_per_worker, epsilon))
                results = [conn.recv() for _, conn in workers]
                fresh = tuple(np.concatenate(x) for x in zip(*(r[0] for r in results), strict=True))
                new = len(fresh[2])
                fresh_loss = self.fresh_loss(fresh)
                self.replay = [*self.replay, fresh][-cfg.replay_iterations :]
                hands += sum(r[1] for r in results)
                samples += new
                iteration += 1
                loss = self.update(new)

                finished = time.time() - start >= cfg.minutes * 60
                if finished or time.time() - last_eval >= cfg.eval_every_minutes * 60:
                    last_eval = time.time()
                    results = self.evaluate()
                    row = {
                        "minutes": round((last_eval - start) / 60, 1), "iteration": iteration, "hands": hands,
                        "decisions": samples, "loss": round(loss, 4), "fresh_loss": round(fresh_loss, 4),
                        "eval": results,
                    }
                    self.history.append(row)
                    (self.run_dir / "metrics.json").write_text(json.dumps(self.history, indent=2))
                    summary = "  ".join(
                        f"{k}: win {r['win_rate']:.3f} lvl {r['avg_levels']:+.2f}" for k, r in results.items()
                    )
                    status = f"[{row['minutes']:6.1f}m] hands {hands:,} loss {loss:.3f} fresh {fresh_loss:.3f}"
                    print(f"{status} | {summary}", flush=True)
                    self.save("latest")
                    reference = results["benchmark" if self.benchmark else "heuristic"]["avg_levels"]
                    if reference > best:
                        best = reference
                        self.save("best")
                if finished:
                    return self.run_dir / "best.pt"
        finally:
            for process, conn in workers:
                try:
                    conn.send(None)
                except (BrokenPipeError, OSError):
                    pass
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
