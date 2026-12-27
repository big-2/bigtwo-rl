"""Baseline agents, from weakest to strongest."""

import numpy as np

from ..core.cards import LEVEL_KEY, SMALL_JOKER, wild_card
from ..core.game import GuandanHand, partner_of
from ..core.match import Score
from ..core.moves import BOMB, PASS_MOVE, SINGLE, Move, bomb_tier
from .base import Agent


class RandomAgent(Agent):
    """Uniformly random legal move."""

    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def act(self, game: GuandanHand, score: Score) -> Move:
        legal = game.legal_moves()
        return legal[self.rng.integers(len(legal))]


class GreedyAgent(Agent):
    """Always plays the weakest non-pass move; ignores teams (like the Big Two greedy agent)."""

    name = "greedy"

    def act(self, game: GuandanHand, score: Score) -> Move:
        moves = [m for m in game.legal_moves() if m.cards]
        if not moves:
            return PASS_MOVE
        return min(moves, key=lambda m: (bomb_tier(m.kind, len(m.cards)), m.key, -len(m.cards)))


class HeuristicAgent(Agent):
    """Team-aware rules: keep combinations intact, let partner win, save bombs for threats."""

    name = "heuristic"

    def act(self, game: GuandanHand, score: Score) -> Move:
        me = game.current_player
        moves = [m for m in game.legal_moves() if m.cards]
        if not moves:
            return PASS_MOVE
        out = [m for m in moves if len(m.cards) == game.cards_left[me]]
        if out:
            return out[0]

        cards = game.hands[me].tolist()
        rank_counts = [sum(cards[r * 4 : r * 4 + 4]) for r in range(13)]
        wild = wild_card(game.level)
        rank_counts[game.level] -= cards[wild]
        partner, opponents = partner_of(me), [(me + 1) % 4, (me + 3) % 4]
        threat = min(game.cards_left[p] for p in opponents if game.cards_left[p])

        def cost(m: Move) -> float:
            """Card strength spent plus damage to the rest of the hand, minus cards shed."""
            value = m.key + 6 * m.cards.count(wild) - 1.5 * len(m.cards)
            used: dict[int, int] = {}
            for c in m.cards:
                if c < SMALL_JOKER and c != wild:
                    used[c >> 2] = used.get(c >> 2, 0) + 1
            for rank, n in used.items():
                have = rank_counts[rank]
                if n < have:
                    value += 14 if have >= 4 > have - n else 3
            return value

        regular = [m for m in moves if m.kind < BOMB]
        bombs = [m for m in moves if m.kind >= BOMB]
        best_bomb = min(bombs, key=lambda m: (bomb_tier(m.kind, len(m.cards)), m.key)) if bombs else None

        if game.last_move is None:
            if game.cards_left[partner] == 1:
                singles = [m for m in regular if m.kind == SINGLE]
                if singles:
                    return min(singles, key=lambda m: m.key)
            if threat <= 3:  # do not lead a shape the opponent can go out on
                regular = [m for m in regular if len(m.cards) != threat] or regular
            return min(regular, key=cost) if regular else best_bomb

        best = min(regular, key=cost) if regular else None
        if game.last_player == partner:
            cheap = best is not None and best.key < LEVEL_KEY - 2 and cost(best) < 9
            return best if cheap and game.last_move.key < 8 and game.cards_left[partner] > 6 else PASS_MOVE
        urgent = game.cards_left[game.last_player] <= 10 or threat <= 6
        if best is not None and (urgent or cost(best) < 14):
            return best
        return best_bomb if best_bomb is not None and urgent else PASS_MOVE
