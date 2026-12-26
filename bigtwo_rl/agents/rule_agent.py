"""Hand-written rule player, also used as the playout policy of the search agent.

Cards are ints 0..51 (``rank << 2 | suit``). A move is a sorted tuple of cards; ``()`` is a pass.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby

from .view_agent import PlayerView, ViewAgent

Move = tuple[int, ...]

ACE, TWO = 11, 12
STRAIGHT, FLUSH, FULL_HOUSE, FOUR_KIND, STRAIGHT_FLUSH = 3, 4, 5, 6, 7


def five_key(move: Move) -> tuple[int, tuple[int, ...]]:
    """(category, tie-break) of a valid five-card hand; matches the action mask's ordering."""
    ranks = sorted((c >> 2 for c in move), reverse=True)
    distinct = set(ranks)
    flush = len({c & 3 for c in move}) == 1
    straight = len(distinct) == 5 and ranks[0] - ranks[4] == 4 and ranks[0] < TWO
    if straight and flush:
        return STRAIGHT_FLUSH, (ranks[0], move[0] & 3)
    if len(distinct) == 2:
        major = max(distinct, key=ranks.count)
        minor = min(distinct, key=ranks.count)
        return (FOUR_KIND if ranks.count(major) == 4 else FULL_HOUSE), (major, minor)
    if flush:
        return FLUSH, tuple(ranks)
    return STRAIGHT, (ranks[0],)


def move_key(move: Move) -> tuple[int, tuple[int, ...]]:
    """Key that orders moves of the same size."""
    if len(move) == 5:
        return five_key(move)
    if len(move) == 3:
        return 0, (move[0] >> 2,)
    return 0, (move[-1],)


def beats(move: Move, last: Move) -> bool:
    """Whether `move` beats `last`."""
    return len(move) == len(last) and move_key(move) > move_key(last)


def five_card_options(hand: Sequence[int]) -> list[Move]:
    """A small representative set of five-card hands, weakest first (not every suit variant)."""
    if len(hand) < 5:
        return []
    by_rank: list[list[int]] = [[] for _ in range(13)]
    by_suit: list[list[int]] = [[] for _ in range(4)]
    for c in hand:
        by_rank[c >> 2].append(c)
        by_suit[c & 3].append(c)
    out: list[list[int]] = []
    for low in range(8):
        if all(by_rank[low : low + 5]):
            out.append([by_rank[low + d][0] for d in range(5)])
    for suited in by_suit:
        if len(suited) >= 5:
            out.append(suited[:5])
        if len(suited) > 5:
            out.append(suited[-5:])
    for major in range(13):
        if len(by_rank[major]) < 3:
            continue
        for minor in range(13):
            if minor != major and len(by_rank[minor]) >= 2:
                out.append(by_rank[major][:3] + by_rank[minor][:2])
                break
        if len(by_rank[major]) == 4:
            kicker = next((c for c in hand if c >> 2 != major), None)
            if kicker is not None:
                out.append([*by_rank[major], kicker])
    return sorted((tuple(sorted(m)) for m in out), key=five_key)


def groups(hand: Sequence[int], n: int) -> list[Move]:
    """Lowest n-of-a-kind for every rank that has one."""
    out = []
    for _, grp in groupby(hand, key=lambda c: c >> 2):
        cards = tuple(grp)
        if len(cards) >= n:
            out.append(cards[:n])
    return out


def rule_move(hand: Sequence[int], last: Move | None, next_count: int) -> Move:
    """Sensible, predictable play. `hand` is sorted; `next_count` is the next player's card count."""
    if last is None:
        return _lead(hand, next_count)

    n = len(last)
    if n == 1:
        higher = [c for c in hand if c > last[0]]
        if not higher:
            return ()
        if next_count == 1:
            return (higher[-1],)
        counts: dict[int, int] = {}
        for c in hand:
            counts[c >> 2] = counts.get(c >> 2, 0) + 1
        loose = [c for c in higher if counts[c >> 2] == 1]
        return (loose[0] if loose else higher[0],)
    if n == 5:
        key = five_key(last)
        return next((m for m in five_card_options(hand) if five_key(m) > key), ())
    key = move_key(last)
    return next((m for m in groups(hand, n) if move_key(m) > key), ())


def _lead(hand: Sequence[int], next_count: int) -> Move:
    fives = five_card_options(hand)
    if fives:
        return fives[0]
    pairs = groups(hand, 2)
    triples = groups(hand, 3)
    paired = {m[0] >> 2 for m in pairs}
    options: list[Move] = []
    if triples and triples[0][0] >> 2 < ACE:
        options.append(triples[0])
    if pairs and pairs[0][0] >> 2 < TWO:
        options.append(pairs[0])
    if next_count > 1:
        single = next((c for c in hand if c >> 2 not in paired), None)
        if single is not None:
            options.append((single,))
    if options:
        return min(options, key=lambda m: m[0] >> 2)
    return pairs[0] if pairs and next_count == 1 else (hand[-1],)


class RuleAgent(ViewAgent):
    """Deterministic rule player: the reference for what an 'obvious' move is."""

    def __init__(self, name: str = "Rules"):
        super().__init__(name)

    def choose(self, view: PlayerView) -> Move:
        return obvious_move(view)


def obvious_move(view: PlayerView) -> Move:
    """The rule player's choice, adjusted to the legal set (e.g. the 3D opening)."""
    move = rule_move(view.hand, view.last, view.counts[1])
    if move in view.legal:
        return move
    if view.first:
        return max(view.legal, key=lambda m: (len(m), [-c for c in m]))
    return () if () in view.legal else min(view.legal, key=lambda m: (len(m), m))
