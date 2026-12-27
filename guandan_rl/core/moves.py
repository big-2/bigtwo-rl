"""Guandan combinations: representation, comparison, generation and validation.

``legal_moves`` is canonical: for each (kind, key, size) it offers one concrete
choice of cards, spending as few wilds as possible and avoiding cards that belong
to a straight flush. Suits are irrelevant otherwise, so this keeps the action set
small. ``interpret`` accepts *any* valid choice of cards (e.g. from a human).
"""

from collections.abc import Iterable
from typing import NamedTuple

from .cards import ACE, BIG_JOKER, BIG_JOKER_KEY, LEVEL_KEY, SMALL_JOKER, SMALL_JOKER_KEY, card_name, wild_card

PASS, SINGLE, PAIR, TRIPLE, FULL_HOUSE, STRAIGHT, TUBE, PLATE, BOMB, STRAIGHT_FLUSH, JOKER_BOMB = range(11)
NUM_KINDS = 11
KIND_NAMES = (
    "pass", "single", "pair", "triple", "full house", "straight",
    "tube", "plate", "bomb", "straight flush", "joker bomb",
)


def _windows(length: int) -> list[tuple[int, ...]]:
    """Consecutive natural ranks, with the ace also usable below 2."""
    low = (ACE, *range(length - 1))
    return [low, *(tuple(range(s, s + length)) for s in range(14 - length))]


STRAIGHTS, TUBES, PLATES = _windows(5), _windows(3), _windows(2)
SEQUENCES = ((STRAIGHT, STRAIGHTS, 1), (TUBE, TUBES, 2), (PLATE, PLATES, 3))


class Move(NamedTuple):
    """A declared combination. ``key`` orders moves of the same kind."""

    kind: int
    key: int
    cards: tuple[int, ...]

    @property
    def is_bomb(self) -> bool:
        return self.kind >= BOMB

    def __str__(self) -> str:
        if self.kind == PASS:
            return "pass"
        return f"{KIND_NAMES[self.kind]} [{' '.join(card_name(c) for c in self.cards)}]"


PASS_MOVE = Move(PASS, 0, ())


def bomb_tier(kind: int, size: int) -> int:
    """4-bomb < 5-bomb < straight flush < 6-bomb < ... < 10-bomb < four jokers."""
    if kind == JOKER_BOMB:
        return 9
    if kind == STRAIGHT_FLUSH:
        return 3
    if kind == BOMB:
        return size - 3 if size <= 5 else size - 2
    return 0


def beats(move: Move, prev: Move) -> bool:
    """Whether ``move`` may be played on top of the non-pass move ``prev``."""
    tier, prev_tier = bomb_tier(move.kind, len(move.cards)), bomb_tier(prev.kind, len(prev.cards))
    if tier != prev_tier:
        return tier > prev_tier
    return move.kind == prev.kind and move.key > prev.key


def _split(counts, level: int) -> tuple[list[int], int]:
    """Return (counts without wilds, number of wilds)."""
    natural = [int(x) for x in counts]
    wild = wild_card(level)
    wilds, natural[wild] = natural[wild], 0
    return natural, wilds


def _straight_flushes(natural: list[int], wilds: int) -> list[tuple[int, int, list[int]]]:
    """Return (key, suit, natural cards) for each makeable straight flush."""
    out = []
    for suit in range(4):
        for ranks in STRAIGHTS:
            cards = [r * 4 + suit for r in ranks if natural[r * 4 + suit]]
            if len(cards) + wilds >= 5:
                out.append((ranks[-1], suit, cards))
    return out


def _same_suit(cards: list[int]) -> bool:
    return len({c & 3 for c in cards}) == 1


def legal_moves(counts, level: int, prev: Move | None = None) -> list[Move]:
    """Generate canonical legal moves; ``prev`` is the move to beat (None = leading)."""
    natural, wilds = _split(counts, level)
    wild = wild_card(level)
    wild_cards = [(), (wild,), (wild, wild)]
    kind = prev.kind if prev else None
    tier = bomb_tier(prev.kind, len(prev.cards)) if prev else 0
    min_key = prev.key if prev else -1
    moves: list[Move] = []

    # Cards per rank, least useful for straight flushes first, spare duplicates next.
    flushes = _straight_flushes(natural, wilds)
    flush_cards = {c for _, _, cards in flushes for c in cards}
    by_rank: list[list[int]] = []
    for rank in range(13):
        held = [c for c in range(rank * 4, rank * 4 + 4) for _ in range(natural[c])]
        if len(held) > 1 and flush_cards:
            held.sort(key=lambda c: (c in flush_cards and natural[c] == 1, c in flush_cards))
        by_rank.append(held)
    num = [len(held) for held in by_rank]
    keys = [LEVEL_KEY if r == level else r for r in range(13)]

    def group(rank: int, size: int) -> tuple[int, ...] | None:
        """Pick ``size`` equal-rank cards; only level cards may be all wild."""
        missing = max(0, size - num[rank])
        if missing > wilds or (num[rank] == 0 and rank != level):
            return None
        return (*by_rank[rank][: size - missing], *wild_cards[missing])

    if tier == 0:
        for k, size in ((SINGLE, 1), (PAIR, 2), (TRIPLE, 3)):
            if prev and kind != k:
                continue
            for rank in range(13):
                if keys[rank] > min_key and (cards := group(rank, size)):
                    moves.append(Move(k, keys[rank], cards))
            for joker, key in ((SMALL_JOKER, SMALL_JOKER_KEY), (BIG_JOKER, BIG_JOKER_KEY)):
                if key > min_key and natural[joker] >= size:
                    moves.append(Move(k, key, (joker,) * size))

        if not prev or kind == FULL_HOUSE:
            pairs = [(r, max(0, 2 - num[r]), group(r, 2)) for r in range(13)]
            pairs = [p for p in pairs if p[2]]
            pairs += [(-1, 0, (j, j)) for j in (SMALL_JOKER, BIG_JOKER) if natural[j] == 2]
            for rank in range(13):
                if keys[rank] <= min_key or not (triple := group(rank, 3)):
                    continue
                spare = wilds - max(0, 3 - num[rank])
                moves += [
                    Move(FULL_HOUSE, keys[rank], triple + pair)
                    for r, used, pair in pairs
                    if r != rank and used <= spare
                ]

        for k, windows, size in SEQUENCES:
            if prev and kind != k:
                continue
            for ranks in windows:
                missing = sum(max(0, size - num[r]) for r in ranks)
                if ranks[-1] <= min_key or missing > wilds:
                    continue
                cards = [c for r in ranks for c in by_rank[r][:size]]
                if k == STRAIGHT and _same_suit(cards):
                    # All one suit would be a straight flush: swap in another suit or skip.
                    swap = next(
                        ((i, c) for i, old in enumerate(cards) for c in by_rank[old >> 2] if c & 3 != old & 3), None
                    )
                    if swap is None:
                        continue
                    cards[swap[0]] = swap[1]
                moves.append(Move(k, ranks[-1], (*cards, *wild_cards[missing])))

    for rank in range(13):
        for size in range(4, num[rank] + wilds + 1):
            t = bomb_tier(BOMB, size)
            if (t > tier or (t == tier and keys[rank] > min_key)) and (cards := group(rank, size)):
                moves.append(Move(BOMB, keys[rank], cards))
    if tier <= 3:
        moves += [
            Move(STRAIGHT_FLUSH, key, (*cards, *wild_cards[5 - len(cards)]))
            for key, _, cards in flushes
            if tier < 3 or key > min_key
        ]
    if natural[SMALL_JOKER] == 2 and natural[BIG_JOKER] == 2:
        moves.append(Move(JOKER_BOMB, 0, (SMALL_JOKER, SMALL_JOKER, BIG_JOKER, BIG_JOKER)))
    if prev:
        moves.append(PASS_MOVE)
    return moves


def interpret(cards: Iterable[int], level: int) -> list[Move]:
    """Return every combination these exact cards can be declared as.

    Wilds can make this ambiguous (``AAKK*`` is two different full houses).
    """
    cards = tuple(sorted(cards))
    size = len(cards)
    if size == 0:
        return [PASS_MOVE]
    if cards == (SMALL_JOKER, SMALL_JOKER, BIG_JOKER, BIG_JOKER):
        return [Move(JOKER_BOMB, 0, cards)]
    wild = wild_card(level)
    natural = [c for c in cards if c != wild]
    jokers = [c for c in natural if c >= SMALL_JOKER]
    ranks = [c >> 2 for c in natural if c < SMALL_JOKER]
    out: list[Move] = []

    def key_of(rank: int) -> int:
        return LEVEL_KEY if rank == level else rank

    if len(set(jokers)) > 1:
        return []
    joker_key = SMALL_JOKER_KEY + jokers[0] - SMALL_JOKER if jokers else None

    if size <= 3 or not jokers:
        if jokers:
            if len(jokers) == size:
                out.append(Move((SINGLE, PAIR)[size - 1], joker_key, cards))
            return out
        if len(set(ranks)) <= 1:
            key = key_of(ranks[0]) if ranks else LEVEL_KEY
            kind = (SINGLE, PAIR, TRIPLE)[size - 1] if size <= 3 else BOMB
            out.append(Move(kind, key, cards))
            if size != 5:
                return out

    if size == 5:
        if jokers:
            if len(jokers) == 2 and len(set(ranks)) == 1:
                out.append(Move(FULL_HOUSE, key_of(ranks[0]), cards))
            return out
        # Without a second natural rank, two wilds form a pair of level cards.
        distinct = set(ranks) if len(set(ranks)) > 1 else set(ranks) | {level}
        if len(distinct) == 2:
            for triple in sorted(distinct):
                pair = next(r for r in distinct if r != triple)
                if triple in ranks or triple == level:
                    if ranks.count(triple) <= 3 and ranks.count(pair) <= 2:
                        out.append(Move(FULL_HOUSE, key_of(triple), cards))
        kind = STRAIGHT_FLUSH if _same_suit(natural) else STRAIGHT
        out += [Move(kind, w[-1], cards) for w in STRAIGHTS if len(set(ranks)) == len(ranks) and set(ranks) <= set(w)]
    elif size == 6 and not jokers:
        for kind, windows, each in SEQUENCES[1:]:
            out += [
                Move(kind, w[-1], cards)
                for w in windows
                if set(ranks) <= set(w) and all(ranks.count(r) <= each for r in w)
            ]
    return out
