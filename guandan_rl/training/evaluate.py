"""Team-vs-team evaluation."""

import math

import numpy as np

from ..agents.base import Agent
from ..core.cards import deal
from ..core.game import GuandanHand
from ..core.match import GuandanMatch, Score


def _play_out(games: list[GuandanHand], scores: list[Score], sides: list[tuple[Agent, Agent]]) -> None:
    """Play all games to completion, batching decisions per agent."""
    while True:
        waiting: dict[int, tuple[Agent, list[int]]] = {}
        for i, game in enumerate(games):
            if not game.done:
                agent = sides[i][game.current_player & 1]
                waiting.setdefault(id(agent), (agent, []))[1].append(i)
        if not waiting:
            return
        for agent, idx in waiting.values():
            for i, move in zip(idx, agent.act_batch([games[i] for i in idx], [scores[i] for i in idx]), strict=True):
                games[i].step(move)


def evaluate_hands(agent: Agent, opponent: Agent, deals: int = 200, seed: int = 0) -> dict[str, float]:
    """Duplicate evaluation: every deal is played twice with the teams swapping cards.

    Hands use a random level and no tribute, so results compare card play alone.
    """
    rng = np.random.default_rng(seed)
    games, scores, sides = [], [], []
    for _ in range(deals):
        hands, level, leader = deal(rng), int(rng.integers(13)), int(rng.integers(4))
        for side in range(2):
            games.append(GuandanHand(hands, level, leader))
            scores.append(Score(levels=(level, level), declarer=leader & 1))
            sides.append((agent, opponent) if side == 0 else (opponent, agent))
    _play_out(games, scores, sides)

    gains = []
    for i, game in enumerate(games):
        winner, gain = game.result()
        gains.append(gain if winner == i % 2 else -gain)
    gains = np.array(gains, dtype=float)
    pairs = gains.reshape(-1, 2).mean(axis=1)
    return {
        "win_rate": float((gains > 0).mean()),
        "avg_levels": float(gains.mean()),
        "avg_levels_stderr": float(pairs.std(ddof=1) / math.sqrt(deals)) if deals > 1 else float("nan"),
        "double_down_rate": float((gains == 3).mean()),
        "double_down_against_rate": float((gains == -3).mean()),
        "hands": len(gains),
    }


def evaluate_matches(agent: Agent, opponent: Agent, matches: int = 50, seed: int = 0) -> dict[str, float]:
    """Play full matches (2 to A, with tribute), alternating sides."""
    live = [GuandanMatch(np.random.default_rng((seed, i))) for i in range(matches)]
    wins = hands = 0
    while live_idx := [i for i, m in enumerate(live) if m.winner is None]:
        sides = [(agent, opponent) if i % 2 == 0 else (opponent, agent) for i in live_idx]
        for i, pair in zip(live_idx, sides, strict=True):
            order = live[i].previous_order
            chooser = pair[order[0] & 1] if order else agent
            live[i].start_hand(chooser.choose_return)
        _play_out([live[i].hand for i in live_idx], [live[i].score for i in live_idx], sides)
        for i in live_idx:
            live[i].finish_hand()
            hands += 1
            wins += live[i].winner is not None and live[i].winner == i % 2
    rate = wins / matches
    return {
        "match_win_rate": rate,
        "match_win_rate_stderr": math.sqrt(rate * (1 - rate) / matches),
        "matches": matches,
        "hands_per_match": hands / matches,
    }
