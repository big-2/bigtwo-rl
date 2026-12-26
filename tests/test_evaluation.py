"""Arena, rule/search agents, and regressions for the training bugs."""

import numpy as np
import pytest
from gymnasium import spaces

from bigtwo_rl.agents import GreedyAgent, PlayerView, RandomAgent, RuleAgent, SearchAgent
from bigtwo_rl.agents.rule_agent import beats, five_card_options, move_key
from bigtwo_rl.core.bigtwo import ToyBigTwoFullRules
from bigtwo_rl.core.cards import string_to_card
from bigtwo_rl.core.game import compute_key_and_hand_type
from bigtwo_rl.evaluation import Table, play_game
from bigtwo_rl.training.multi_player_buffer_enhanced import MultiPlayerRolloutBuffer


def cards(text: str) -> tuple[int, ...]:
    return tuple(sorted(string_to_card(c) for c in text.split()))


def test_deal_depends_only_on_seed():
    a, b = ToyBigTwoFullRules(), ToyBigTwoFullRules()
    a.reset(seed=0)
    np.random.random(7)
    b.reset(seed=0)
    assert np.array_equal(a.hands, b.hands)
    b.reset(seed=1)
    assert not np.array_equal(a.hands, b.hands)


@pytest.mark.parametrize("agent", [RandomAgent(), GreedyAgent(), RuleAgent()])
def test_every_masked_move_is_accepted_and_history_is_complete(agent):
    # play_game raises if the engine rejects a move the mask allowed
    for seed in range(60):
        game = play_game([agent] * 4, seed, record=True)
        assert game.cards_left[game.winner] == 0
        assert sum(len(t.move) for t in game.turns) == 52 - sum(game.cards_left)


def test_engine_accepts_all_moves_the_mask_allows():
    table = Table()
    for seed in range(15):
        game = ToyBigTwoFullRules(4, track_move_history=True)
        game.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while not game.done:
            view, slots = table.view(game)
            assert (() in view.legal) == (view.last is not None)
            for move in view.legal:
                if move:
                    mask = np.zeros(52, dtype=bool)
                    mask[list(move)] = True
                    assert game._is_legal_play(mask)
            move = list(view.legal)[rng.integers(len(view.legal))]
            assert game.play_hand_move(game.current_player, [slots.card.index(c) for c in move])


def test_view_never_leaks_hidden_cards_beyond_the_unseen_pool():
    game = play_game([RandomAgent()] * 4, 3, record=True)
    for t in game.turns:
        hidden = sorted(c for p in range(4) if p != t.seat for c in t.hands[p])
        assert t.view.unseen == hidden
        assert t.view.hand == t.hands[t.seat]


def test_rule_ordering_matches_action_mask_ordering():
    rng = np.random.default_rng(0)
    fives = [m for _ in range(200) for m in five_card_options(sorted(rng.choice(52, 13, replace=False).tolist()))]
    assert len(fives) > 100
    for a, b in zip(fives, fives[1:], strict=False):
        (ka, ta), (kb, tb) = compute_key_and_hand_type(list(a)), compute_key_and_hand_type(list(b))
        assert beats(a, b) == ((ta.value, ka) > (tb.value, kb))
    assert move_key(cards("3D 3S")) > move_key(cards("3C 3H"))


def test_search_plays_two_then_straight():
    """Holding only a big 2 and a straight, facing a single: take control with the 2."""
    hand = list(cards("4D 5C 6H 7S 8D 2S"))
    last = cards("9D")
    unseen = [c for c in range(52) if c not in hand and c not in last]
    view = PlayerView(
        hand=hand, last=last, counts=[6, 2, 3, 4],
        legal={(): 0, cards("2S"): 6}, unseen=unseen[:9],
    )
    assert SearchAgent(deals=60, seed=1).choose(view) == cards("2S")


def _buffer(steps: int) -> MultiPlayerRolloutBuffer:
    return MultiPlayerRolloutBuffer(steps, spaces.Box(0, 1, (2,)), spaces.Discrete(4), "cpu", 1.0, 1.0, 1)


def test_terminal_reward_reaches_earlier_turns_but_not_the_next_game():
    import torch as th

    buffer = _buffer(20)
    buffer.reset()
    for t in range(20):
        buffer.add(
            np.zeros((1, 2)), np.zeros((1, 1)), np.zeros(1), np.zeros(1), th.zeros(1), th.zeros(1),
            current_player=np.array([t % 4]), action_masks=np.ones((1, 4)),
        )
        if t == 11:
            buffer.assign_final_game_rewards([-1.0, -0.5, -0.25, 1.0])
    buffer.compute_multi_player_gae(1.0, 1.0)
    for player, reward in enumerate([-1.0, -0.5, -0.25, 1.0]):
        assert np.allclose(buffer.returns[player:12:4, 0], reward)
        assert np.allclose(buffer.returns[12 + player :: 4, 0], 0.0)


def test_game_end_survives_carryover():
    import torch as th

    buffer = _buffer(8)
    buffer.reset()
    for t in range(8):
        buffer.add(
            np.zeros((1, 2)), np.zeros((1, 1)), np.zeros(1), np.zeros(1), th.zeros(1), th.zeros(1),
            current_player=np.array([t % 4]), action_masks=np.ones((1, 4)),
        )
    buffer.assign_final_game_rewards([0.0, 0.0, 0.0, 1.0])
    carry = buffer.get_carryover(4)
    buffer.reset()
    buffer.prime_with_carryover(carry)
    assert buffer.game_end[:4, 0].all()
    assert not buffer.game_end[4:].any()
