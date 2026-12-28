"""A player that follows the short rule list in ``docs/guandan_strategy.md``.

It exists to test the advice: if the rules are right, a player using nothing else should win. Each rule
can be switched off to measure what it is worth.
"""

import numpy as np

from ..core.cards import SMALL_JOKER, wild_card
from ..core.game import GuandanHand, partner_of
from ..core.match import Score
from ..core.moves import (
    BOMB,
    FULL_HOUSE,
    PAIR,
    PASS_MOVE,
    PLATE,
    SINGLE,
    STRAIGHT,
    TRIPLE,
    TUBE,
    Move,
    bomb_tier,
)
from .base import Agent
from .lock import lock_in

RULES = {
    "plan": "keep the number of plays left (minus bombs) as low as possible",
    "low": "lead the lowest cards of a shape first",
    "deny": "do not lead the shape an opponent with 1-3 or 5 cards can go out on",
    "feed": "lead a low single to a partner with 1 card, a pair to one with 2",
    "yield": "pass on your partner's play unless a cheap overtake removes a play",
    "patience": "pass when beating a play would cost you an extra play later",
    "bombs": "bomb only to stop a player about to go out or when at most one play remains (off: bomb whenever stuck)",
    "spare": "also use a four-card bomb of jacks or lower once your partner has passed",
    "lock": "with 14 cards or fewer, play a proven win when there is one (see lock.py)",
}
SIZE = {SINGLE: 1, PAIR: 2, TRIPLE: 3, FULL_HOUSE: 5, STRAIGHT: 5}
# Average value of leading each shape, in levels, when it keeps the plan intact.
SHAPE = {SINGLE: 0.0, TRIPLE: -0.02, PAIR: -0.04, STRAIGHT: -0.05, TUBE: -0.09, FULL_HOUSE: -0.1, PLATE: -0.1}
JACK, QUEEN, KING = 9, 10, 11


class RulesAgent(Agent):
    """Plays by RULES, minus any named in ``without``. Needs the Rust engine for planning."""

    name = "rules"

    def __init__(self, without: tuple[str, ...] = ()):
        import guandan_engine

        if unknown := set(without) - set(RULES):
            raise ValueError(f"Unknown rules: {sorted(unknown)}")
        self.on = {rule: rule not in without for rule in RULES}
        self._plan = guandan_engine.plan

    def _plays_left(self, hand: np.ndarray, level: int, move: Move = PASS_MOVE) -> int:
        """Plays needed to empty the hand after ``move``, less one for every bomb."""
        rest = hand.astype(np.uint8)
        np.subtract.at(rest, list(move.cards), 1)
        plays, bombs = self._plan(rest, level)
        return plays - bombs

    def act(self, game: GuandanHand, score: Score) -> Move:
        me = game.current_player
        moves = [m for m in game.legal_moves() if m.cards]
        if not moves:
            return PASS_MOVE
        for m in moves:
            if len(m.cards) == game.cards_left[me]:
                return m
        if self.on["lock"] and game.cards_left[me] <= 14 and (lock := lock_in(game)):
            return lock.next_move(game.last_move is None)
        hand, level = game.hands[me], game.level
        after = {m: self._plays_left(hand, level, m) for m in moves}
        normal = [m for m in moves if m.kind < BOMB]
        bombs = [m for m in moves if m.kind >= BOMB]
        wild = wild_card(level)
        bomb = min(
            bombs, key=lambda m: (after[m], m.cards.count(wild), bomb_tier(m.kind, len(m.cards)), m.key), default=None
        )
        if game.last_move is None:
            return self._lead(game, normal, after) if normal else bomb
        now = self._plays_left(hand, level)
        # Cheapest beater that damages the plan least.
        beat = min(normal, key=lambda m: (after[m] if self.on["plan"] else 0, m.key, m.cards.count(wild)), default=None)
        if game.last_player == partner_of(me):
            return self._over_partner(game, beat, after, now)
        return self._over_opponent(game, beat, bomb, after, now)

    def _lead(self, game: GuandanHand, normal: list[Move], after: dict[Move, int]) -> Move:
        me, level = game.current_player, game.level
        left = game.cards_left
        joker = game.hands[me][SMALL_JOKER:].any()
        least = min(after[m] for m in normal)
        highest = {k: max((m.key for m in normal if m.kind == k), default=0) for k in SHAPE}

        def value(m: Move) -> float:
            size, v = SIZE.get(m.kind, 6), SHAPE[m.kind]
            v -= 0.4 * (after[m] - least) if self.on["plan"] else 0
            v -= 0.1 * m.cards.count(wild_card(level))
            if m.kind == SINGLE and not joker:
                v -= 0.08
            v += (-0.02 if self.on["low"] else 0.02) * m.key
            if self.on["deny"]:
                for seat, cost in (((me + 1) % 4, 0.6), ((me + 3) % 4, 0.35)):
                    if left[seat] == size:
                        v -= cost
                        # If the shape is unavoidable, lead it as high as possible.
                        v += 0.05 * m.key if m.key == highest[m.kind] else 0
            if self.on["feed"] and left[partner_of(me)] == size <= 2:
                v += 0.25
            return v

        return max(normal, key=value)

    def _over_partner(self, game: GuandanHand, beat: Move | None, after: dict[Move, int], now: int) -> Move:
        if beat is None:
            return PASS_MOVE
        if not self.on["yield"]:
            return beat if after[beat] <= now else PASS_MOVE
        cheap = game.last_move.key < QUEEN and beat.key <= KING and after[beat] < now
        return beat if cheap or after[beat] <= 0 or game.cards_left[game.current_player] <= 2 else PASS_MOVE

    def _over_opponent(
        self, game: GuandanHand, beat: Move | None, bomb: Move | None, after: dict[Move, int], now: int
    ) -> Move:
        left = game.cards_left[game.last_player]
        if beat is not None:
            extra = after[beat] - now
            if not self.on["patience"] or extra <= 0 or (left <= 2 and extra <= 2):
                return beat
        if bomb is None:
            return PASS_MOVE
        if not self.on["bombs"]:
            return bomb
        over = game.last_move.kind >= BOMB
        urgent = left <= (5 if over else 2)
        closing = after[bomb] <= 0 or (after[bomb] == 1 and (over or left <= 10))
        partner = game.recent[partner_of(game.current_player)]
        spare = (
            self.on["spare"]
            and not over
            and partner is not None
            and not partner.cards
            and len(bomb.cards) == 4
            and bomb.key <= JACK
        )
        return bomb if urgent or closing or spare else PASS_MOVE
