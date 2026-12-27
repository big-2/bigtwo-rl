"""Card encoding for Guandan (two decks, 108 cards).

A hand is a length-54 count vector (each entry 0-2). Card type ``rank * 4 + suit``
covers the 52 suited cards; 52 is the small joker and 53 the big joker.
Ranks are natural: 0 = "2" ... 12 = "A". The level is a rank as well.
"""

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "DCHS"
HEARTS = 2
ACE = 12
TEN = 8
SMALL_JOKER, BIG_JOKER = 52, 53
NUM_TYPES = 54
HAND_SIZE = 27

# Strength keys: natural ranks keep 0-12, then level card < small joker < big joker.
LEVEL_KEY, SMALL_JOKER_KEY, BIG_JOKER_KEY = 13, 14, 15
NUM_KEYS = 16

FULL_DECK = np.repeat(np.arange(NUM_TYPES, dtype=np.int64), 2)


def wild_card(level: int) -> int:
    """Return the card type that is wild at this level (heart of the level rank)."""
    return level * 4 + HEARTS


def strength(card: int, level: int) -> int:
    """Return the comparison key of a card played as a single."""
    if card >= SMALL_JOKER:
        return SMALL_JOKER_KEY + card - SMALL_JOKER
    rank = card >> 2
    return LEVEL_KEY if rank == level else rank


def card_name(card: int) -> str:
    """Return e.g. ``TH``, ``SJ`` or ``BJ``."""
    if card == SMALL_JOKER:
        return "SJ"
    if card == BIG_JOKER:
        return "BJ"
    return RANKS[card >> 2] + SUITS[card & 3]


def parse_card(name: str) -> int:
    """Inverse of :func:`card_name`."""
    name = name.strip().upper().replace("10", "T")
    if name in ("SJ", "BJ"):
        return SMALL_JOKER if name == "SJ" else BIG_JOKER
    if len(name) != 2 or name[0] not in RANKS or name[1] not in SUITS:
        raise ValueError(f"Unknown card: {name!r}")
    return RANKS.index(name[0]) * 4 + SUITS.index(name[1])


def counts_from_cards(cards) -> np.ndarray:
    """Convert an iterable of card types to a count vector."""
    return np.bincount(np.asarray(list(cards), dtype=np.int64), minlength=NUM_TYPES).astype(np.int8)


def cards_from_counts(counts) -> list[int]:
    """Convert a count vector to a sorted list of card types."""
    return [c for c, n in enumerate(counts) for _ in range(int(n))]


def deal(rng: np.random.Generator) -> np.ndarray:
    """Deal four 27-card hands as a (4, 54) count array."""
    deck = rng.permutation(FULL_DECK)
    return np.stack([counts_from_cards(deck[i * HAND_SIZE : (i + 1) * HAND_SIZE]) for i in range(4)])
