"""Search player: deal the unseen cards at random, play each candidate out, keep the best."""

from __future__ import annotations

import random
from collections.abc import Sequence

from .rule_agent import TWO, Move, five_card_options, five_key, rule_move
from .view_agent import PlayerView, ViewAgent


def playout(hands: list[list[int]], player: int, last: Move | None, passes: int) -> tuple[int, list[int]]:
    """Finish a game with rule play. Mutates `hands`; returns (winner, cards left)."""
    while True:
        hand = hands[player]
        move = rule_move(hand, last, len(hands[(player + 1) & 3]))
        if move:
            for c in move:
                hand.remove(c)
            if not hand:
                return player, [len(h) for h in hands]
            last, passes = move, 0
        else:
            passes += 1
            if passes == 3:
                last, passes = None, 0
        player = (player + 1) & 3


def playout_after(hands: Sequence[Sequence[int]], move: Move, last: Move | None, passes: int) -> tuple[int, list[int]]:
    """Seat 0 makes `move`, then everyone plays by the rules."""
    table = [list(h) for h in hands]
    if move:
        for c in move:
            table[0].remove(c)
        if not table[0]:
            return 0, [len(h) for h in table]
        return playout(table, 1, move, 0)
    passes += 1
    return playout(table, 1, None, 0) if passes == 3 else playout(table, 1, last, passes)


class SearchAgent(ViewAgent):
    """Monte Carlo search over hidden hands.

    Only uses information a real player has: own hand, cards played so far and card counts.
    """

    def __init__(self, deals: int = 40, max_fives: int = 8, seed: int | None = None, name: str = "Search", flair: float = 0.06):
        """Args:
        deals: Random deals of the hidden cards evaluated per decision (strength vs time).
        max_fives: Cap on five-card candidates considered.
        seed: Seed for reproducible play.
        name: Agent name.
        flair: Style budget. Among moves whose estimated win chance is within this much of the
            best (0.06 = 6 points), prefer the one that keeps five-card combos and 2s in hand.
            Free up to about 0.1 in testing; 0.2 costs win rate. 0 turns it off.
        name: Agent name.
        """
        super().__init__(name)
        self.deals = deals
        self.max_fives = max_fives
        self.flair = flair
        self.rng = random.Random(seed)

    def candidates(self, view: PlayerView) -> list[Move]:
        fives = sorted((m for m in view.legal if len(m) == 5), key=five_key)
        others = [m for m in view.legal if len(m) != 5]
        if len(fives) > self.max_fives:
            # evenly spaced from weakest to strongest
            step = (len(fives) - 1) / (self.max_fives - 1)
            fives = [fives[round(i * step)] for i in range(self.max_fives)]
        return others + fives

    def deal(self, view: PlayerView) -> list[list[int]]:
        """Guess the hidden hands uniformly at random."""
        unseen = list(view.unseen)
        self.rng.shuffle(unseen)
        _, a, b, _ = view.counts
        return [view.hand, sorted(unseen[:a]), sorted(unseen[a : a + b]), sorted(unseen[a + b :])]

    def evaluate(self, view: PlayerView) -> dict[Move, float]:
        """Estimated value of each candidate: win chance minus a small penalty for cards left."""
        moves = self.candidates(view)
        for move in moves:
            if len(move) == len(view.hand):
                return {move: 1.0}
        if len(moves) == 1:
            return {moves[0]: 0.0}
        totals = dict.fromkeys(moves, 0.0)
        for _ in range(self.deals):
            table = self.deal(view)
            for move in moves:  # same deals for every move, so luck cancels out
                winner, left = playout_after(table, move, view.last, view.passes)
                totals[move] += 1.0 if winner == 0 else -0.02 * left[0]
        return {m: t / self.deals for m, t in totals.items()}

    def choose(self, view: PlayerView) -> Move:
        values = self.evaluate(view)
        best = max(values, key=lambda m: (values[m], len(m)))  # on a tie, shed more cards
        if self.flair <= 0 or len(best) == len(view.hand):
            return best
        close = [m for m in values if values[m] >= values[best] - self.flair]
        return max(close, key=lambda m: (_potential(view.hand, m), values[m], len(m)))


def _potential(hand: Sequence[int], move: Move) -> int:
    """What a hand still promises after `move`: a five-card combo counts 2, each 2 counts 1."""
    kept = [c for c in hand if c not in move]
    return 2 * bool(five_card_options(kept)) + sum(c >> 2 == TWO for c in kept)
