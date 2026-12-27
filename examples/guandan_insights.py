"""Strategy statistics from simulated self-play hands.

Two kinds of evidence:
- descriptive: what the agent does, and how starting cards relate to results;
- what-if: at sampled decisions, play the same deal out twice, once per option, and
  average the difference. This measures the effect of the choice itself, which
  win rates alone cannot (e.g. players who bomb often already hold strong hands).
"""

import argparse
import copy
import json
import multiprocessing as mp
from collections import defaultdict

import numpy as np
import torch

from guandan_rl.agents import DMCAgent
from guandan_rl.core.cards import BIG_JOKER, LEVEL_KEY, SMALL_JOKER, deal, wild_card
from guandan_rl.core.features import encode_actions, encode_state
from guandan_rl.core.game import GuandanHand, partner_of, team_of
from guandan_rl.core.match import Score
from guandan_rl.core.moves import (
    BOMB, FULL_HOUSE, KIND_NAMES, PAIR, PASS, PLATE, SINGLE, STRAIGHT, STRAIGHT_FLUSH, TRIPLE, TUBE,
    _split, _straight_flushes, legal_moves,
)

REGULAR = (SINGLE, PAIR, TRIPLE, FULL_HOUSE, STRAIGHT, TUBE, PLATE)
HOLDINGS = ("big jokers", "small jokers", "wilds", "other level cards", "aces", "natural bombs", "straight flush")


def stage(cards: int) -> str:
    """Bucket a card count."""
    return "21-27" if cards > 20 else "11-20" if cards > 10 else "6-10" if cards > 5 else "1-5"


def holdings(hand: np.ndarray, level: int) -> list[int]:
    """Count the features listed in HOLDINGS."""
    natural, wilds = _split(hand, level)
    ranks = [sum(natural[r * 4 : r * 4 + 4]) for r in range(13)]
    return [
        int(hand[BIG_JOKER]), int(hand[SMALL_JOKER]), wilds, ranks[level], ranks[12] if level != 12 else 0,
        sum(n >= 4 for n in ranks), int(bool(_straight_flushes(natural, 0))),
    ]


def margin(game: GuandanHand, team: int) -> int:
    winner, gain = game.result()
    return gain if winner == team else -gain


def candidate_tests(game: GuandanHand, moves: list, values: np.ndarray) -> list[tuple[str, str, int, int]]:
    """Return (question, bucket, option A, option B) for this decision; A minus B is measured."""
    me = game.current_player
    wild = wild_card(game.level)
    out = []

    def best(test) -> int | None:
        idx = [i for i, m in enumerate(moves) if test(m)]
        return max(idx, key=lambda i: values[i]) if idx else None

    def add(question: str, bucket: str, a: int | None, b: int | None) -> None:
        if a is not None and b is not None and a != b:
            out.append((question, bucket, a, b))

    if any(len(m.cards) == game.cards_left[me] for m in moves):
        return out  # going out now is always right; not a strategic choice
    mine = game.cards_left[me]
    regular = best(lambda m: PASS < m.kind < BOMB)
    bomb = best(lambda m: m.kind >= BOMB)
    natural, _ = _split(game.hands[me], game.level)
    ranks = [sum(natural[r * 4 : r * 4 + 4]) for r in range(13)]

    def breaks_bomb(m) -> bool:
        """Whether a normal play takes cards out of a natural four-of-a-kind or better."""
        used = [0] * 13
        for c in m.cards:
            if c < SMALL_JOKER and c != wild:
                used[c >> 2] += 1
        return PASS < m.kind < BOMB and any(u and n >= 4 > n - u for u, n in zip(used, ranks, strict=True))

    breaking, intact = best(breaks_bomb), best(lambda m: PASS < m.kind < BOMB and not breaks_bomb(m))
    if game.last_move is None:
        add("lead by breaking a bomb vs keeping it whole", stage(mine), breaking, intact)
        for name, seat in (("partner", partner_of(me)), ("next opponent", (me + 1) % 4), ("last opponent", (me + 3) % 4)):
            for size, kind in ((1, SINGLE), (2, PAIR)):
                if game.cards_left[seat] == size:
                    this = best(lambda m, k=kind: m.kind == k)
                    other = best(lambda m, k=kind: PASS < m.kind < BOMB and m.kind != k)
                    add(f"lead a {KIND_NAMES[kind]} when a player has {size} left", name, this, other)
        long = best(lambda m: m.kind in (STRAIGHT, TUBE, PLATE, FULL_HOUSE))
        short = best(lambda m: m.kind in (SINGLE, PAIR, TRIPLE))
        add("lead 5-6 card combo vs single/pair/triple", stage(mine), long, short)
        for kind in REGULAR:
            this = best(lambda m, k=kind: m.kind == k)
            other = best(lambda m, k=kind: PASS < m.kind < BOMB and m.kind != k)
            add(f"lead {KIND_NAMES[kind]} vs best other shape", stage(mine), this, other)
        add("lead bomb vs best normal lead", stage(mine), bomb, regular)
        low, high = best(lambda m: m.kind == SINGLE and m.key < 8), best(lambda m: m.kind == SINGLE and m.key >= 11)
        add("lead low single (2-9) vs high single (K+)", stage(mine), low, high)
        return out

    pass_ = best(lambda m: m.kind == PASS)
    owner = game.last_player
    if owner == partner_of(me):
        top = game.last_move.key
        strength = "low (2-9)" if top < 8 else "mid (T-Q)" if top < 11 else "high (K+)"
        if game.last_move.kind < BOMB:
            add("overtake partner (no bomb) vs pass", f"partner's play {strength}", regular, pass_)
            add("overtake partner (no bomb) vs pass", f"partner has {stage(game.cards_left[owner])}", regular, pass_)
            add("bomb partner vs pass", "all", bomb, pass_)
        return out
    left = game.cards_left[owner]
    if regular is None and bomb is not None:
        rest = np.array(game.hands[me])
        np.subtract.at(rest, list(moves[bomb].cards), 1)
        turns, bombs = turns_needed(rest, game.level)
        size = "0-1" if turns <= 1 else "2" if turns == 2 else "3-4" if turns <= 4 else "5-6" if turns <= 6 else "7+"
        add("bomb opponent vs pass, by turns I still need after it", size, bomb, pass_)
        add("bomb opponent vs pass, by bombs kept after it", "2+" if bombs > 1 else str(bombs), bomb, pass_)
        close = "1-2" if left <= 2 else "3-5" if left <= 5 else "6-10" if left <= 10 else "11+"
        add("bomb opponent vs pass, by cards they have", close, bomb, pass_)
        add("bomb opponent vs pass, partner status", "out" if not game.cards_left[partner_of(me)] else "still in", bomb, pass_)
    if game.last_move.kind < BOMB:
        add("beat by breaking a bomb vs pass", f"opponent has {stage(left)}", breaking if intact is None else None, pass_)
        add("beat opponent normally vs pass", f"opponent has {stage(left)}", regular, pass_)
        if regular is None:
            add("bomb opponent vs pass (nothing else beats it)", f"opponent has {stage(left)}", bomb, pass_)
            add("bomb opponent vs pass (nothing else beats it)", f"I have {stage(mine)}", bomb, pass_)
            add("bomb opponent vs pass, by shape", KIND_NAMES[game.last_move.kind], bomb, pass_)
            bombs = _bomb_count(game.hands[me], game.level)
            add("bomb opponent vs pass, by bombs held", "1" if bombs <= 1 else "2" if bombs == 2 else "3+", bomb, pass_)
        else:
            add("bomb vs beat normally", f"opponent has {stage(left)}", bomb, regular)
        clean = best(lambda m: PASS < m.kind < BOMB and wild not in m.cards)
        spend = best(lambda m: PASS < m.kind < BOMB and wild in m.cards)
        if clean is None:
            add("spend wild on normal play vs pass", stage(mine), spend, pass_)
    else:
        add("over-bomb opponent vs pass", f"opponent has {stage(left)}", bomb, pass_)
    return out


def turns_needed(hand: np.ndarray, level: int) -> tuple[int, int]:
    """Rough (normal plays, bombs) needed to empty a hand: bombs first, then longest combinations."""
    hand, turns, bombs = np.array(hand), 0, 0
    while hand.any():
        moves = legal_moves(hand, level)
        # Among bombs take the largest; otherwise the most cards, then the lowest.
        move = max(moves, key=lambda m: (m.kind >= BOMB, len(m.cards), -m.key))
        np.subtract.at(hand, list(move.cards), 1)
        bombs += move.kind >= BOMB
        turns += move.kind < BOMB
    return turns, bombs


def _bomb_count(hand: np.ndarray, level: int) -> int:
    """Natural bombs, plus one if wilds are needed to make the first."""
    natural, wilds = _split(hand, level)
    ranks = [sum(natural[r * 4 : r * 4 + 4]) for r in range(13)]
    return sum(n >= 4 for n in ranks) or int(any(n + wilds >= 4 for n in ranks))


@torch.no_grad()
def score_moves(agent: DMCAgent, games: list[GuandanHand], scores: list[Score]) -> list[np.ndarray]:
    """Predicted values of each legal move in each game."""
    legal = [g.legal_moves() for g in games]
    sizes = [len(m) for m in legal]
    states = np.stack([encode_state(g, s) for g, s in zip(games, scores, strict=True)])
    actions = np.concatenate([encode_actions(g, m) for g, m in zip(games, legal, strict=True)])
    index = torch.from_numpy(np.repeat(np.arange(len(games)), sizes))
    values = agent.net(torch.from_numpy(states), torch.from_numpy(actions), index).numpy()
    return np.split(values, np.cumsum(sizes)[:-1])


def play_out(agent: DMCAgent, games: list[GuandanHand], scores: list[Score], width: int = 512) -> None:
    """Finish every game with the agent in all seats."""
    todo = list(range(len(games)))[::-1]
    active: list[int] = []
    while todo or active:
        while todo and len(active) < width:
            active.append(todo.pop())
        active = [i for i in active if not games[i].done]
        if active:
            for i, move in zip(
                active, agent.act_batch([games[i] for i in active], [scores[i] for i in active]), strict=True
            ):
                games[i].step(move)


def simulate(args: tuple) -> dict:
    """Worker: play hands, log behaviour, and run what-if playouts."""
    path, hands, tests_per_hand, seed, only = args
    torch.set_num_threads(1)
    agent, rng = DMCAgent.load(path), np.random.default_rng((seed, 77))
    games, scores = [], []
    for _ in range(hands):
        level = int(rng.integers(13))
        games.append(GuandanHand(deal(rng), level, int(rng.integers(4))))
        scores.append(Score((level, level)))
    start = [[holdings(g.hands[p], g.level) for p in range(4)] for g in games]
    leaders = [g.current_player for g in games]
    logs: list[list[tuple]] = [[] for _ in games]
    pool: list[list[tuple]] = [[] for _ in games]
    trick_log: list[list[tuple]] = [[] for _ in games]

    for first in range(0, hands, 256):
        active = list(range(first, min(hands, first + 256)))
        while active := [i for i in active if not games[i].done]:
            values = score_moves(agent, [games[i] for i in active], [scores[i] for i in active])
            for i, value in zip(active, values, strict=True):
                game, moves = games[i], games[i].legal_moves()
                pick, me = int(value.argmax()), game.current_player
                last = game.last_move
                owner = -1 if last is None else (game.last_player - me) % 4
                options = {m.kind for m in moves}
                logs[i].append((
                    me, game.cards_left[me], owner, last.kind if last else -1, moves[pick].kind, moves[pick].key,
                    max(options) >= BOMB, len(moves) > 1, moves[pick].cards.count(wild_card(game.level)),
                    game.cards_left[game.last_player] if last else 0, bool(options & set(REGULAR)),
                ))
                tests = [t for t in candidate_tests(game, moves, value) if not only or any(o in t[0] for o in only)]
                if tests:
                    question, bucket, a, b = tests[rng.integers(len(tests))]
                    snapshot = copy.deepcopy(game)
                    item = (question, bucket, moves[a], moves[b], snapshot, scores[i], moves[pick])
                    # Reservoir-sample decisions so every stage of the hand is represented.
                    seen = trick_log[i]
                    seen.append(())
                    if len(pool[i]) < tests_per_hand:
                        pool[i].append(item)
                    elif (j := rng.integers(len(seen))) < tests_per_hand:
                        pool[i][j] = item
                game.step(moves[pick])

    branches, branch_scores, meta = [], [], []
    for i, items in enumerate(pool):
        for question, bucket, a, b, snapshot, score, chosen in items:
            for move in (a, b):
                game = copy.deepcopy(snapshot)
                game.step(move)
                branches.append(game)
                branch_scores.append(score)
            meta.append((question, bucket, snapshot.current_player, chosen == a, chosen == b, i))
    play_out(agent, branches, branch_scores)
    what_if = [
        (q, bucket, margin(branches[2 * k], team_of(me)), margin(branches[2 * k + 1], team_of(me)), a, b)
        for k, (q, bucket, me, a, b, _) in enumerate(meta)
    ]
    bombs_left = [[_bomb_count(g.hands[p], g.level) if g.cards_left[p] else 0 for p in range(4)] for g in games]
    return {
        "start": start, "leaders": leaders, "orders": [g.finish_order for g in games],
        "margins": [margin(g, 0) for g in games], "logs": logs, "what_if": what_if, "bombs_left": bombs_left,
    }


def summarise(parts: list[dict]) -> dict:
    """Turn raw logs into tables."""
    merged = {k: [x for p in parts for x in p[k]] for k in parts[0]}
    out: dict = {"hands": len(merged["margins"])}
    margins = np.array(merged["margins"], dtype=float)
    out["result_mix"] = {str(g): float((abs(margins) == g).mean()) for g in (1, 2, 3)}
    lead_team = np.array([p & 1 for p in merged["leaders"]])
    lead_margin = np.where(lead_team == 0, margins, -margins)
    out["opening_lead"] = {"win_rate": float((lead_margin > 0).mean()), "avg_levels": float(lead_margin.mean())}

    # Regress the result on the difference in starting cards between the two teams.
    start = np.array(merged["start"], dtype=float)
    diff = start[:, [0, 2]].sum(axis=1) - start[:, [1, 3]].sum(axis=1)
    x = np.column_stack([diff, np.where(lead_team == 0, 1.0, -1.0)])
    names = [*HOLDINGS, "opening lead"]
    for target, y in (("levels", margins), ("win", (margins > 0) - 0.5)):
        gram = np.linalg.inv(x.T @ x)
        beta = gram @ x.T @ y
        residual = y - x @ beta
        se = np.sqrt(np.diag(gram) * residual.var())
        out[f"card_value_{target}"] = {n: [float(b), float(s)] for n, b, s in zip(names, beta, se, strict=True)}
        out[f"card_value_{target}_r2"] = float(1 - residual.var() / y.var())

    leads, bombs, partner, shapes = defaultdict(lambda: defaultdict(int)), {}, {}, defaultdict(int)
    lead_keys, bomb_count, first_bomb, wild_use = defaultdict(list), [], [], defaultdict(int)
    bomb_wins = [0, 0]
    for hand, order in zip(merged["logs"], merged["orders"], strict=True):
        per_player = [0] * 4
        last_kind = {}
        for n, (me, left, owner, _, kind, key, can_bomb, choice, wilds, owner_left, _) in enumerate(hand):
            last_kind[me] = kind if kind != PASS else last_kind.get(me, PASS)
            if owner == -1:
                leads[stage(left)][KIND_NAMES[kind]] += 1
                lead_keys[KIND_NAMES[kind]].append(key)
            if owner in (1, 3) and can_bomb and choice:
                row = bombs.setdefault(f"opponent has {stage(owner_left)}", [0, 0])
                row[0] += kind >= BOMB
                row[1] += 1
            if owner == 2 and choice:
                row = partner.setdefault(stage(owner_left), [0, 0])
                row[0] += kind == PASS
                row[1] += 1
            if kind >= BOMB:
                if not any(per_player):
                    first_bomb.append(27 - left)
                per_player[me] += 1
                follow = next((h for h in hand[n + 1 :] if h[4] >= BOMB or h[2] == -1), None)
                bomb_wins[0] += follow is None or follow[2] == -1
                bomb_wins[1] += 1
            if wilds:
                wild_use[KIND_NAMES[kind]] += wilds
        bomb_count.append(sum(per_player))
        shapes[KIND_NAMES[last_kind[order[0]]]] += 1
    total = lambda d: {k: v / sum(d.values()) for k, v in sorted(d.items(), key=lambda kv: -kv[1])}  # noqa: E731
    out["lead_mix"] = {s: total(d) for s, d in leads.items()}
    out["lead_median_key"] = {k: float(np.median(v)) for k, v in lead_keys.items()}
    out["bomb_rate_when_possible"] = {k: [a / b, b] for k, (a, b) in bombs.items()}
    out["pass_rate_on_partner"] = {k: [a / b, b] for k, (a, b) in partner.items()}
    out["bombs_per_hand"] = float(np.mean(bomb_count))
    out["bomb_wins_trick"] = bomb_wins[0] / max(1, bomb_wins[1])
    out["wild_use"] = total(wild_use)
    out["first_out_final_play"] = total(shapes)
    left = np.array(merged["bombs_left"])
    out["hands_ending_with_unused_bomb"] = float((left > 0).any(axis=1).mean())

    def level_stats(rows: list[tuple]) -> list[float] | None:
        """Mean, standard error and count of the level difference."""
        x = [r[0] for r in rows]
        return [float(np.mean(x)), float(np.std(x) / np.sqrt(len(x))), len(x)] if len(x) >= 50 else None

    tests = defaultdict(list)
    for question, bucket, a, b, chose_a, chose_b in merged["what_if"]:
        tests[question, bucket].append((a - b, (a > 0) - (b > 0), chose_a, chose_b))
    out["what_if"] = [
        {
            "question": q, "when": bucket, "n": len(rows),
            "levels": float(np.mean([r[0] for r in rows])),
            "stderr": float(np.std([r[0] for r in rows]) / np.sqrt(len(rows))),
            "win_rate": float(np.mean([r[1] for r in rows])),
            "agent_picks_first": float(np.mean([r[2] for r in rows])),
            "when_agent_picks_first": level_stats([r for r in rows if r[2]]),
            "when_agent_does_not": level_stats([r for r in rows if not r[2]]),
        }
        for (q, bucket), rows in sorted(tests.items()) if len(rows) >= 100
    ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--hands", type=int, default=8000)
    parser.add_argument("--tests-per-hand", type=int, default=6, help="what-if decisions sampled per hand")
    parser.add_argument("--only", nargs="*", default=[], help="keep what-if questions containing any of these strings")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="write JSON here instead of stdout")
    args = parser.parse_args()
    chunk = 500
    seeds = [args.seed * 100_000 + i for i in range(max(1, args.hands // chunk))]
    jobs = [(args.model, chunk, args.tests_per_hand, seed, args.only) for seed in seeds]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        text = json.dumps(summarise(pool.map(simulate, jobs, chunksize=1)), indent=1)
    if args.out:
        with open(args.out, "w") as file:
            file.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
