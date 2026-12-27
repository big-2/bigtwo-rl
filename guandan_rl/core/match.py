"""Full Guandan match: levels, passing A, and tribute between hands."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from .cards import ACE, BIG_JOKER, HEARTS, NUM_TYPES, SMALL_JOKER, TEN, deal, strength, wild_card
from .game import GuandanHand, team_of
from .moves import _split, _straight_flushes

# (hand counts, level, legal return cards) -> chosen card
ReturnPolicy = Callable[[np.ndarray, int, list[int]], int]


class Score(NamedTuple):
    """Match score between hands. The declarers' level is the one being played."""

    levels: tuple[int, int] = (0, 0)
    declarer: int = 0
    ace_failures: tuple[int, int] = (0, 0)

    @property
    def level(self) -> int:
        return self.levels[self.declarer]


def advance(score: Score, winner: int, gain: int, ace_failure_limit: int | None = 3) -> tuple[Score, int | None]:
    """Apply a hand result and return (new score, match winner or None).

    A team wins by declaring at A and finishing 1st+2nd or 1st+3rd. Each other
    result for a team declaring at A is a failure; at the limit it drops to 2.
    """
    levels, failures, declarer = list(score.levels), list(score.ace_failures), score.declarer
    if levels[declarer] == ACE:
        if winner == declarer and gain >= 2:
            return score, winner
        failures[declarer] += 1
        if ace_failure_limit is None:
            failures[declarer] = min(failures[declarer], 2)
        elif failures[declarer] >= ace_failure_limit:
            levels[declarer], failures[declarer] = 0, 0
        if winner != declarer:
            levels[winner] = min(ACE, levels[winner] + gain)
    else:
        levels[winner] = min(ACE, levels[winner] + gain)
    return Score(tuple(levels), winner, tuple(failures)), None


def _flush_cards(hand: np.ndarray, level: int) -> set[int]:
    return {c for _, _, cards in _straight_flushes(*_split(hand, level)) for c in cards}


def tribute_card(hand: np.ndarray, level: int) -> int:
    """Highest card excluding wilds; equal cards are chosen to keep straight flushes."""
    wild, keep = wild_card(level), _flush_cards(hand, level)
    options = [c for c in range(NUM_TYPES) if hand[c] and c != wild]
    return max(options, key=lambda c: (strength(c, level), c not in keep))


def return_options(hand: np.ndarray, level: int) -> list[int]:
    """Cards of rank 10 or lower, never the wild. Falls back to the lowest card."""
    wild = wild_card(level)
    held = [c for c in range(NUM_TYPES) if hand[c] and c != wild]
    low = [c for c in held if c < SMALL_JOKER and c >> 2 <= TEN]
    return low or [min(held, key=lambda c: strength(c, level))]


def default_return(hand: np.ndarray, level: int, options: list[int]) -> int:
    """Return the lowest card that breaks no straight flush, bomb, triple or pair if possible."""
    keep = _flush_cards(hand, level)

    def cost(card: int) -> tuple:
        rank = card >> 2
        size = int(hand[rank * 4 : rank * 4 + 4].sum()) if card < SMALL_JOKER else 9
        return card in keep, rank == level, size, strength(card, level), card & 3 == HEARTS

    return min(options, key=cost)


class Tribute(NamedTuple):
    """One exchange: ``giver`` paid ``card`` and got ``returned`` back."""

    giver: int
    receiver: int
    card: int
    returned: int


def exchange_tribute(
    hands: np.ndarray, order: list[int], level: int, choose_return: ReturnPolicy = default_return
) -> tuple[int, list[Tribute]]:
    """Exchange cards in place based on the previous finishing order; return (leader, exchanges)."""
    first, second, third, last = order
    double = team_of(first) == team_of(second)
    givers = [third, last] if double else [last]
    if sum(int(hands[g, BIG_JOKER]) for g in givers) == 2:
        return first, []  # anti-tribute

    paid = {g: tribute_card(hands[g], level) for g in givers}
    # Higher tribute goes to 1st place and that giver leads; ties favour the player after 1st.
    givers.sort(key=lambda g: (-strength(paid[g], level), (g - first) % 4))
    receivers = [first, second][: len(givers)]
    for giver, receiver in zip(givers, receivers, strict=True):
        hands[giver, paid[giver]] -= 1
        hands[receiver, paid[giver]] += 1
    exchanges = []
    for giver, receiver in zip(givers, receivers, strict=True):
        options = return_options(hands[receiver], level)
        card = choose_return(hands[receiver].copy(), level, options)
        if card not in options:
            raise ValueError(f"Illegal return card: {card}")
        hands[receiver, card] -= 1
        hands[giver, card] += 1
        exchanges.append(Tribute(giver, receiver, paid[giver], card))
    return givers[0], exchanges


class GuandanMatch:
    """Sequence of hands until one team passes A."""

    def __init__(
        self,
        rng: np.random.Generator | None = None,
        score: Score | None = None,
        ace_failure_limit: int | None = 3,
    ):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.score = score or Score()
        self.ace_failure_limit = ace_failure_limit
        self.previous_order: list[int] | None = None
        self.hand: GuandanHand | None = None
        self.tributes: list[Tribute] = []
        self.winner: int | None = None

    def start_hand(self, choose_return: ReturnPolicy = default_return, hands: np.ndarray | None = None) -> GuandanHand:
        """Deal (or use ``hands``), exchange tribute and return the new hand."""
        if self.winner is not None:
            raise RuntimeError("Match is over")
        hands = deal(self.rng) if hands is None else np.array(hands, dtype=np.int8)
        known = np.zeros((4, NUM_TYPES), dtype=np.int8)
        if self.previous_order is None:
            leader, self.tributes = int(self.rng.integers(4)), []
        else:
            leader, self.tributes = exchange_tribute(hands, self.previous_order, self.score.level, choose_return)
            for t in self.tributes:
                known[t.receiver, t.card] += 1
                known[t.giver, t.returned] += 1
        # A receiver may hand back the very card type received; never claim more than is held.
        self.hand = GuandanHand(hands, self.score.level, leader, np.minimum(known, hands))
        return self.hand

    def finish_hand(self) -> tuple[int, int]:
        """Score the completed hand and return (winning team, levels gained)."""
        winner, gain = self.hand.result()
        self.previous_order = list(self.hand.finish_order)
        self.score, self.winner = advance(self.score, winner, gain, self.ace_failure_limit)
        return winner, gain
