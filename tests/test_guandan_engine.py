"""The Rust engine must agree with the Python reference implementation."""

import numpy as np
import pytest
import torch

engine = pytest.importorskip("guandan_engine")

from guandan_rl.agents import QNetwork  # noqa: E402
from guandan_rl.core.cards import FULL_DECK, NUM_TYPES, deal  # noqa: E402
from guandan_rl.core.features import encode_actions, encode_state  # noqa: E402
from guandan_rl.core.game import GuandanHand  # noqa: E402
from guandan_rl.core.match import Score, exchange_tribute  # noqa: E402

NONE = np.zeros((4, NUM_TYPES), dtype=np.uint8)


def numpy_weights(net: torch.nn.Module) -> dict[str, np.ndarray]:
    return {k: v.numpy() for k, v in net.state_dict().items()}


def clustered_deal(rng: np.random.Generator) -> np.ndarray:
    """Deal hands rich in bombs and straight flushes by shuffling only locally."""
    noise = rng.normal(0, rng.uniform(1, 40), size=108)
    by_suit = rng.random() < 0.5
    order = np.argsort((FULL_DECK % 4 * 13 + FULL_DECK // 4 if by_suit else FULL_DECK) + noise)
    return np.stack([np.bincount(FULL_DECK[order[i * 27 : i * 27 + 27]], minlength=54) for i in range(4)])


@pytest.mark.parametrize("seed", range(4))
def test_random_hands_match_reference(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = QNetwork(32)
    nets = engine.Nets(numpy_weights(net))
    for n in range(40):
        hands = (deal(rng) if n % 2 else clustered_deal(rng)).astype(np.uint8)
        level, leader, known = int(rng.integers(13)), int(rng.integers(4)), NONE
        if n % 4 < 2:
            order = [int(p) for p in rng.permutation(4)]
            fast_hands, fast_leader, fast_known = engine.tribute(hands, order, level)
            slow_hands = hands.astype(np.int8)
            leader, swaps = exchange_tribute(slow_hands, order, level)
            known = np.zeros((4, NUM_TYPES), dtype=np.int64)
            for t in swaps:
                known[t.receiver, t.card] += 1
                known[t.giver, t.returned] += 1
            known = np.minimum(known, slow_hands).astype(np.uint8)
            assert (fast_hands == slow_hands).all() and fast_leader == leader and (fast_known == known).all()
            hands = fast_hands
        slow = GuandanHand(hands, level, leader, known)
        fast = engine.Hand(hands, level, leader, known, leader & 1)
        score = Score((level, level), leader & 1)
        while not slow.done:
            moves = slow.legal_moves()
            assert [(k, key, tuple(c)) for k, key, c in fast.legal()] == [tuple(m) for m in moves]
            assert fast.current_player == slow.current_player
            state, actions = encode_state(slow, score), encode_actions(slow, moves)
            assert (fast.state() == state).all()
            assert (fast.actions() == actions).all()
            if rng.random() < 0.1:
                with torch.no_grad():
                    index = torch.zeros(len(moves), dtype=torch.long)
                    q = net(torch.from_numpy(state[None]), torch.from_numpy(actions), index).numpy()
                np.testing.assert_allclose(fast.q(nets), q, atol=1e-4)
            pick = int(rng.integers(len(moves)))
            slow.step(moves[pick])
            fast.step(pick)
        winner, gain = slow.result()
        assert fast.done and fast.margin() == (gain if winner == 0 else -gain)


def test_resampling_keeps_visible_cards():
    for seed in range(50):
        hands, level, leader, known = engine.deal(seed, True)
        hand = engine.Hand(hands, level, leader, known, 0)
        new = hand.resampled(1, seed)
        assert (new[1] == hands[1]).all()
        assert (new.sum(axis=0) == 2).all() and (new.sum(axis=1) == 27).all()
        assert (new >= known).all()
        assert (new != hands).any()


def test_evaluation_is_fair_and_repeatable():
    torch.manual_seed(0)
    nets = engine.Nets(numpy_weights(QNetwork(32)))
    result = engine.evaluate(nets, nets, 64, 3)
    assert (result.sum(axis=1) == 0).all()  # same player on both sides of a duplicate deal
    assert (result == engine.evaluate(nets, nets, 64, 3, threads=1)).all()
