"""Tests for Guandan features, rewards, agents and training."""

import numpy as np
import pytest
import torch

from guandan_rl.agents import DMCAgent, GreedyAgent, HeuristicAgent, QNetwork, RandomAgent
from guandan_rl.core import GuandanMatch, Score
from guandan_rl.core.cards import ACE
from guandan_rl.core.features import ACTION_DIM, STATE_DIM, STATE_SLICES, SUIT_PERMUTATIONS, encode_actions, encode_state
from guandan_rl.training import LevelReward, MatchEquityReward, TrainConfig, Trainer, evaluate_hands, evaluate_matches
from guandan_rl.training.rewards import match_equity
from guandan_rl.training.trainer import SelfPlay


def _random_states(n_hands=5):
    rng, match = np.random.default_rng(0), GuandanMatch(np.random.default_rng(0))
    for _ in range(n_hands):
        game = match.start_hand()
        while not game.done:
            yield game, match.score
            legal = game.legal_moves()
            game.step(legal[rng.integers(len(legal))])
        match.finish_hand()


def test_feature_shapes_and_card_accounting():
    for game, score in _random_states():
        state, actions = encode_state(game, score), encode_actions(game, game.legal_moves())
        assert state.shape == (STATE_DIM,)
        assert actions.shape == (len(game.legal_moves()), ACTION_DIM)
        me = game.current_player
        others = sum(n for p, n in enumerate(game.cards_left) if p != me)
        assert state[STATE_SLICES["own_cards"]].sum() == game.cards_left[me]
        assert state[STATE_SLICES["unseen_cards"]].sum() == others
        assert state.max() <= 12


def test_state_does_not_leak_hidden_hands():
    for game, score in _random_states(2):
        before = encode_state(game, score)
        others = [p for p in range(4) if p != game.current_player]
        saved = game.hands.copy()
        game.hands[others] = 0
        assert (encode_state(game, score) == before).all()
        game.hands[:] = saved


def test_suit_permutation_matches_relabelled_game():
    suits = (1, 0, 2, 3)  # swap diamonds and clubs
    order = [r * 4 + s for r in range(13) for s in suits] + [52, 53]
    state_order, action_order = SUIT_PERMUTATIONS[2]
    assert list(state_order[:54]) == order
    for game, score in _random_states(2):
        state, actions = encode_state(game, score), encode_actions(game, game.legal_moves())
        saved = (game.hands, game.played, game.known, game.last_move, game.recent)
        relabel = lambda m: m and m._replace(cards=tuple(order.index(c) for c in m.cards))  # noqa: E731
        moves = [relabel(m) for m in game.legal_moves()]
        game.hands, game.played, game.known = (x[:, order] for x in saved[:3])
        game.last_move, game.recent = relabel(game.last_move), [relabel(m) for m in game.recent]
        assert (encode_state(game, score) == state[state_order]).all()
        assert (encode_actions(game, moves) == actions[:, action_order]).all()
        game.hands, game.played, game.known, game.last_move, game.recent = saved


@pytest.mark.parametrize("reward", [LevelReward(), MatchEquityReward()])
def test_rewards_are_zero_sum_and_ordered(reward):
    score = Score((5, 5), 0)
    for winner in range(2):
        values = [reward.team_rewards(score, winner, gain) for gain in (1, 2, 3)]
        assert all(a + b == pytest.approx(0) for a, b in values)
        assert 0 < values[0][winner] < values[1][winner] < values[2][winner]


def test_equity_is_symmetric_and_knows_ace_rules():
    equity = match_equity()
    for s, v in equity.items():
        mirror = Score(s.levels[::-1], 1 - s.declarer, s.ace_failures[::-1])
        assert v + equity[mirror] == pytest.approx(1, abs=1e-3)
    reward, at_ace = MatchEquityReward(), Score((ACE, 8), 0)
    failed, passed = (reward.team_rewards(at_ace, 0, gain)[0] for gain in (1, 2))
    assert failed < 0.1 * passed


@pytest.mark.parametrize("mode", ["hands", "matches"])
def test_selfplay_gives_partners_the_same_return(mode):
    runner = SelfPlay(QNetwork(32), 2, "levels", 0, mode)
    states, actions, returns = runner.collect(300, 0.5)
    assert len(states) == len(actions) == len(returns) >= 300
    assert set(np.round(np.abs(returns) * 3).astype(int)) <= {1, 2, 3}


def test_duplicate_evaluation_is_exactly_even_for_identical_agents():
    result = evaluate_hands(GreedyAgent(), GreedyAgent(), deals=20)
    assert result["avg_levels"] == 0
    assert result["win_rate"] == 0.5


def test_baseline_ladder():
    assert evaluate_hands(GreedyAgent(), RandomAgent(0), deals=60)["avg_levels"] > 0
    assert evaluate_hands(HeuristicAgent(), GreedyAgent(), deals=60)["avg_levels"] > 0
    assert evaluate_matches(HeuristicAgent(), RandomAgent(0), matches=6)["match_win_rate"] > 0.5


def test_training_smoke_and_checkpoint_roundtrip(tmp_path):
    config = TrainConfig(
        save_dir=str(tmp_path), minutes=0.001, workers=1, envs_per_worker=2, decisions_per_worker=200,
        hidden=32, batch_size=64, eval_deals=2, device="cpu",
    )
    trainer = Trainer(config)
    agent = DMCAgent.load(trainer.train())
    for a, b in zip(agent.net.state_dict().values(), trainer.average.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert (tmp_path / "guandan" / "metrics.json").exists()
