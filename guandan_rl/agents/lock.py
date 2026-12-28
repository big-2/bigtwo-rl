"""Hands that cannot be stopped: a provable "you go out next" rule.

Sort the plays that make up a hand into three groups, given the cards nobody has seen yet:

- *stoppers*: bombs that beat every play the unseen cards could make (an equal bomb is not enough);
- *safe*: other plays that no unseen cards can beat;
- *weak*: everything else.

**Theorem.** On lead with ``weak <= stoppers + 1`` you go out, whatever the other three players hold or do, and
none of them makes more than ``weak - 1`` plays first.

*Proof.* Lead every safe play: nobody can beat it, so you lead again. Then lead weak plays one at a time. If one is
beaten, everyone else has acted at most once when the turn comes back; play a stopper, which beats whatever is on
the table and cannot be beaten, so you lead again. The last weak play empties the hand, so it needs no stopper:
at most ``weak - 1`` stoppers are used. If nobody beats a weak play you keep the lead and have a stopper to spare;
lead spare stoppers before the last weak play. Others only play after a weak lead that is not the last, once each.
Unseen cards only ever shrink, so a stopper or safe play stays one. QED

Facing a play, the same holds once you take the lead with a stopper or safe play.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from ..core.game import GuandanHand
from ..core.match import Score
from ..core.moves import PASS_MOVE, Move, beats, bomb_tier, legal_moves
from .base import Agent


class Lock(NamedTuple):
    """A way to play the hand that cannot be stopped."""

    safe: tuple[Move, ...]
    stoppers: tuple[Move, ...]
    weak: tuple[Move, ...]
    entry: Move | None = None  # the play that takes the lead, if someone else has it

    def next_move(self, leading: bool) -> Move:
        """The proven play."""
        if self.entry is not None:
            return self.entry
        if not leading:
            return self.stoppers[0]
        if self.safe:
            return self.safe[0]
        if len(self.weak) > 1 or not self.stoppers:
            return self.weak[0]
        return self.stoppers[0]


def is_bomb(move: Move) -> bool:
    return bomb_tier(move.kind, len(move.cards)) > 0


class _Search:
    def __init__(self, unseen: np.ndarray, level: int, largest: int):
        self.level = level
        # `legal_moves` lists one move for every kind, key and size the cards can make.
        moves = [m for m in legal_moves(unseen.tolist(), level) if len(m.cards) <= largest]
        self.bombs = [m for m in moves if is_bomb(m)]
        self.others = [m for m in moves if not is_bomb(m)]
        self.group = lru_cache(maxsize=None)(self._group)
        self.failed: dict[tuple[int, ...], int] = {}

    def _group(self, kind: int, key: int, size: int) -> str:
        move = Move(kind, key, (0,) * size)
        if is_bomb(move):
            if all(beats(move, b) for b in self.bombs):
                return "stoppers"
            return "weak" if any(beats(b, move) for b in self.bombs) else "safe"
        return "weak" if self.bombs or any(beats(m, move) for m in self.others) else "safe"

    def split(self, hand: list[int], spare: int) -> list[tuple[str, Move]] | None:
        """Split ``hand`` so that stoppers + ``spare`` >= weak plays."""
        first = next((c for c, n in enumerate(hand) if n), None)
        if first is None:
            return [] if spare >= 0 else None
        key = tuple(hand)
        if self.failed.get(key, -99) >= spare:
            return None
        options = [(self.group(m.kind, m.key, len(m.cards)), m) for m in legal_moves(hand, self.level) if first in m.cards]
        options.sort(key=lambda x: (x[0] == "weak", -len(x[1].cards)))
        for group, move in options:
            rest = hand.copy()
            for c in move.cards:
                rest[c] -= 1
            after = self.split(rest, spare + (group == "stoppers") - (group == "weak"))
            if after is not None:
                return [(group, move), *after]
        self.failed[key] = spare
        return None


def find_lock(hand: np.ndarray, unseen: np.ndarray, level: int, largest: int, to_beat: Move | None = None) -> Lock | None:
    """Look for a hand split that cannot be stopped.

    Args:
        hand: own card counts.
        unseen: counts of all cards the other players still hold.
        level: rank being played.
        largest: most cards any other player holds.
        to_beat: play on the table, or None when leading.

    A result is a proof. None is not a disproof: splits outside ``legal_moves``' choice of cards are not tried.

    """
    search, hand = _Search(np.asarray(unseen), level, largest), [int(n) for n in hand]

    def lock(cards: list[int], entry: Move | None) -> Lock | None:
        found = search.split(cards, 1)
        if found is None:
            return None
        return Lock(*(tuple(m for g, m in found if g == group) for group in ("safe", "stoppers", "weak")), entry)

    if to_beat is None:
        return lock(hand, None)
    for move in legal_moves(hand, level, to_beat):
        if move == PASS_MOVE:
            continue
        rest = hand.copy()
        for c in move.cards:
            rest[c] -= 1
        if not any(rest):
            return Lock((), (), (), move)
        if search.group(move.kind, move.key, len(move.cards)) != "weak" and (found := lock(rest, move)):
            return found
    return None


def lock_in(game: GuandanHand) -> Lock | None:
    """``find_lock`` for the player to act, using only what that player can see."""
    me = game.current_player
    unseen = np.delete(game.hands, me, axis=0).sum(axis=0)  # public: the deck minus own and played cards
    others = max(n for p, n in enumerate(game.cards_left) if p != me)
    return find_lock(game.hands[me], unseen, game.level, others, game.last_move)


class LockAgent(Agent):
    """Plays a proven win when it finds one, and asks another agent otherwise."""

    name = "lock"

    def __init__(self, agent: Agent, max_cards: int = 14):
        self.agent, self.max_cards = agent, max_cards

    def act(self, game: GuandanHand, score: Score) -> Move:
        if game.cards_left[game.current_player] <= self.max_cards and (lock := lock_in(game)):
            return lock.next_move(game.last_move is None)
        return self.agent.act(game, score)
