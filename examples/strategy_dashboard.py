"""Simulate games and build a self-contained HTML dashboard of strength and creativity.

Usage:
  python examples/strategy_dashboard.py --out reports/strategy.html \
      --bot "Search=search:40" --bot "Network=models/strategic/final.zip" \
      --reference "Old bot=models/old.zip:legacy" --games 400

Bot specs: search:<deals>[:<flair>], rule, greedy, random, or a model .zip. Add ":legacy" for
checkpoints trained before the memory/lead fixes, so they see the inputs they were trained on.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bigtwo_rl.agents import GreedyAgent, PPOAgent, RandomAgent, RuleAgent, SearchAgent
from bigtwo_rl.agents.rule_agent import TWO, obvious_move
from bigtwo_rl.evaluation import PLAYS, GameRecord, Table, analyse_seat, play_game, summarise

BUILT_IN = {"rule": RuleAgent, "greedy": GreedyAgent, "random": RandomAgent}
TEMPLATE = Path(__file__).with_name("strategy_dashboard.html")


def make_agent(spec: str):
    """Build an agent from a command-line spec."""
    if spec in BUILT_IN:
        return BUILT_IN[spec]()
    if spec.startswith("search"):
        _, deals, flair, *_ = [*spec.split(":"), "", ""]
        return SearchAgent(int(deals or 40), flair=float(flair or 0.06))
    path, _, flag = spec.partition(":")
    with contextlib.redirect_stdout(io.StringIO()):
        agent = PPOAgent(path, deterministic=True, deterministic_strategy="argmax")
    agent.legacy_obs = flag == "legacy"
    return agent


def _worker_init() -> None:
    import torch

    torch.set_num_threads(1)


def _play_block(job: tuple[str, str, int, int, bool]) -> tuple[int, list[tuple[GameRecord, int]]]:
    """One hero against three opponents with rotating seats. Returns wins and, if asked, the games."""
    hero, opponent, first, count, record = job
    h, o, table = make_agent(hero), make_agent(opponent), Table()
    wins, kept = 0, []
    for i in range(first, first + count):
        seats = [o] * 4
        seats[i % 4] = h
        game = play_game(seats, i, record=record, table=table)
        wins += game.winner == i % 4
        if record:
            kept.append((game, i % 4))
    return wins, kept


def replay(game: GameRecord, seat: int, play: str) -> dict:
    """Compact replay, rotated so the bot is seat 0, with notes on its key decisions."""
    steps = []
    for t in game.turns:
        note = ""
        if t.seat == seat and len(t.view.legal) > 1:
            obvious = obvious_move(t.view)
            hand = t.hands[seat]
            if [c >> 2 for c in obvious] != [c >> 2 for c in t.move]:
                if not t.move:
                    note = "Could have played, but held back"
                elif t.move[-1] >> 2 == TWO:
                    note = "Spends a big 2 where the obvious move doesn't"
                else:
                    note = "Not the obvious move"
        if len(t.move) == len(t.hands[t.seat]):
            note = "Goes out"
        steps.append({"s": (t.seat - seat) % 4, "m": list(t.move), "o": list(obvious) if note.startswith(("Not", "Spends", "Could")) else None, "n": note})
    return {
        "seed": game.seed,
        "play": play,
        "hands": [game.turns[0].hands[(seat + k) % 4] for k in range(4)],
        "steps": steps,
    }


def pick_replays(games: list[tuple[GameRecord, int]], per_play: int) -> list[dict]:
    """Shortest clean examples of each named play. These are highlights, not typical games."""
    found = defaultdict(list)
    for game, seat in games:
        for play in analyse_seat(game, seat).plays:
            found[play].append((game, seat))
    out, used = [], set()
    for play in PLAYS:
        for game, seat in sorted(found[play], key=lambda g: len(g[0].turns)):
            if game.seed not in used:
                used.add(game.seed)
                out.append(replay(game, seat, play))
                if sum(r["play"] == play for r in out) == per_play:
                    break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", action="append", required=True, metavar="NAME=SPEC", help="bot under test (repeatable)")
    parser.add_argument("--reference", action="append", default=[], metavar="NAME=SPEC", help="earlier models to compare with")
    parser.add_argument("--games", type=int, default=400, help="games per matchup")
    parser.add_argument("--seed", type=int, default=1_000_000, help="first deal; every matchup uses the same deals")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replays", type=int, default=2, help="replays per named play for the first bot")
    parser.add_argument("--out", type=Path, default=Path("reports/strategy.html"))
    args = parser.parse_args()

    bots = dict(b.split("=", 1) for b in args.bot)
    refs = dict(r.split("=", 1) for r in args.reference)
    refs |= {"Rule-based": "rule", "Greedy": "greedy"}
    players = bots | refs
    opponents = {"Greedy": "greedy", "Rule-based": "rule"} | {k: v for k, v in refs.items() if v not in BUILT_IN}

    # strategy is measured at one common table: three rule-based opponents, same deals
    chunk = 25
    jobs = []
    for name, spec in players.items():
        for opp, opp_spec in opponents.items():
            if name == opp or (name not in bots and opp not in ("Greedy", "Rule-based")):
                continue
            for first in range(0, args.games, chunk):
                size = min(chunk, args.games - first)
                jobs.append(((name, opp), (spec, opp_spec, args.seed + first, size, opp == "Rule-based")))
        if spec == "rule":  # the rule bot's own habits, against itself
            for first in range(0, args.games, chunk):
                jobs.append(((name, name), (spec, spec, args.seed + first, min(chunk, args.games - first), True)))

    start = time.time()
    wins: dict = defaultdict(int)
    recorded: dict = defaultdict(list)
    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
        for (key, _), (won, games) in zip(jobs, pool.map(_play_block, [j for _, j in jobs]), strict=True):
            wins[key] += won
            if games:
                recorded[key[0]] += games

    def rate(key: tuple[str, str]) -> dict:
        p = wins[key] / args.games
        return {"p": round(p, 4), "ci": round(1.96 * math.sqrt(p * (1 - p) / args.games), 4)}

    strategy = {name: summarise(games) for name, games in recorded.items()}
    lead = next(iter(bots))
    data = {
        "date": time.strftime("%Y-%m-%d"),
        "games": args.games,
        "bots": list(bots),
        "players": list(players),
        "opponents": list(opponents),
        "wins": {f"{a}|{b}": rate((a, b)) for a, b in wins if a != b},
        "strategy": strategy,
        "plays": PLAYS,
        "replayBot": lead,
        "replays": pick_replays(recorded[lead], args.replays),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    args.out.write_text(TEMPLATE.read_text().replace("/*DATA*/null", payload))
    args.out.with_suffix(".json").write_text(json.dumps({k: v for k, v in data.items() if k != "replays"}, indent=2))
    print(f"{sum(j[1][3] for j in jobs)} games in {time.time() - start:.0f}s -> {args.out}")
    for (a, b) in wins:
        if a != b:
            r = rate((a, b))
            print(f"  {a:>14} vs 3x {b:<14} {r['p']:.1%} ±{r['ci']:.1%}")


if __name__ == "__main__":
    main()
