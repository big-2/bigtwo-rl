"""Check the unstoppable-hand theorem against three players who see everything and work together."""

import copy

import numpy as np
import pytest

from guandan_rl.agents.lock import find_lock, is_bomb, lock_in
from guandan_rl.core.cards import FULL_DECK
from guandan_rl.core.game import GuandanHand
from guandan_rl.core.moves import PASS, legal_moves


def random_spot(rng):
    """Few ranks, so bombs and near-misses are common."""
    level = int(rng.integers(13))
    ranks = rng.choice(15, 5, replace=False)
    deck = FULL_DECK[np.isin(np.where(FULL_DECK < 52, FULL_DECK // 4, FULL_DECK - 39), ranks)]
    cards = rng.permutation(deck)
    sizes = [int(rng.integers(1, 10)), *(int(n) for n in rng.integers(1, 6, 3))]
    if sum(sizes) > len(cards):
        return None
    ends = np.cumsum([0, *sizes])
    hands = np.stack([np.bincount(cards[a:b], minlength=54) for a, b in zip(ends[:-1], ends[1:], strict=True)])
    return GuandanHand(hands, level, int(rng.integers(4)))


def attack(game, allowed, plays, seen):
    """Try every line of the other three players. Player 0 follows the proven plan, re-derived every turn."""
    if 0 in game.finish_order:
        return
    assert not game.done, "both opponents went out first"
    key = (game.hands.tobytes(), game.current_player, game.last_move, game.last_player, game.passes, tuple(plays))
    if key in seen:
        return
    seen.add(key)
    player = game.current_player
    if player == 0:
        lock = lock_in(game)
        assert lock is not None, "the lock was lost"
        moves = [lock.next_move(game.last_move is None)]
    else:
        moves = game.legal_moves()
    for move in moves:
        after = copy.deepcopy(game)
        after.step(move)
        counts = list(plays)
        counts[player] += move.kind != PASS
        assert player == 0 or counts[player] <= allowed
        attack(after, allowed, counts, seen)


@pytest.mark.parametrize("seed", range(4))
def test_nobody_can_stop_a_locked_hand(seed):
    rng, checked, bombs, facing = np.random.default_rng(seed), 0, 0, 0
    while checked < 60:
        game = random_spot(rng)
        if game is None:
            continue
        while not game.done and game.current_player != 0:
            moves = game.legal_moves()
            game.step(moves[int(rng.integers(len(moves)))])
        if game.done or not game.cards_left[0]:
            continue
        lock = lock_in(game)
        if lock is None or (len(lock.weak) < 2 and rng.random() < 0.8):
            continue
        attack(game, max(len(lock.weak) - 1, 0), [0] * 4, set())
        checked += 1
        bombs += len(lock.stoppers) > 0
        facing += lock.entry is not None
    assert bombs > 5 and facing > 5


def hand(*cards):
    return np.bincount(cards, minlength=54)


def test_equal_bomb_is_not_a_stopper():
    # Four kings, a 5 and a 6 (level 2). The other four kings are out: a tie cannot take the lead back.
    mine = hand(44, 45, 46, 47, 12, 16)
    assert find_lock(mine, hand(44, 45, 46, 47, 52), 0, 5) is None
    assert find_lock(mine, hand(40, 41, 42, 43, 52), 0, 5) is not None


def test_one_more_weak_play_breaks_the_guarantee():
    """The bound is tight: with two weak plays too many, some opponents do stop you."""
    # On lead with a 5 and a 6, no bomb: an ace takes the lead, and that player never gives it back.
    game = GuandanHand(np.stack([hand(12, 16), hand(48, 20), hand(8), hand(21, 25)]), 0, 0)
    assert lock_in(game) is None
    for lead in range(2):
        g = copy.deepcopy(game)
        g.step(g.legal_moves()[lead])
        g.step(next(m for m in g.legal_moves() if 48 in m.cards))
        while g.last_move is not None:
            g.step(g.legal_moves()[0])
        assert g.legal_moves()[0].kind != PASS
        g.step(g.legal_moves()[0])
        assert g.finish_order == [1]


def test_only_matching_sizes_let_a_player_out():
    """No play outside bombs has four cards, or more than six, so those hands cannot go out in one reply."""
    rng = np.random.default_rng(0)
    for _ in range(100):
        moves = legal_moves(np.bincount(rng.choice(FULL_DECK, 27, replace=False), minlength=54).tolist(), 3)
        assert {len(m.cards) for m in moves if not is_bomb(m)} <= {1, 2, 3, 5, 6}


def test_guide_example():
    """The worked example in docs/guandan_strategy.md: 7, 99, KKKK, and no bigger bomb unseen."""
    hand, unseen = np.zeros(54, dtype=int), np.zeros(54, dtype=int)
    hand[[5 * 4, 7 * 4, 7 * 4 + 1, *range(11 * 4, 11 * 4 + 4)]] = 1
    unseen[[*range(8 * 4, 8 * 4 + 4), 12 * 4, 12 * 4 + 1, 53]] = 1  # TTTT, AA, big joker
    lock = find_lock(hand, unseen, level=0, largest=4)
    assert lock and len(lock.weak) == 2 and len(lock.stoppers) == 1
    unseen[[12 * 4 + 2, 12 * 4 + 3]] = 1  # now AAAA is possible
    assert find_lock(hand, unseen, level=0, largest=4) is None
