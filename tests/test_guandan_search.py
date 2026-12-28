"""Search-guided trainer on the Rust engine."""

import numpy as np
import pytest
import torch

engine = pytest.importorskip("guandan_engine")

from guandan_rl.agents import DMCAgent  # noqa: E402
from guandan_rl.agents.fast import FULL_DIM, FastQNetwork, ValueNetwork  # noqa: E402
from guandan_rl.core.match import Score  # noqa: E402
from guandan_rl.training.search_trainer import (  # noqa: E402
    FULL_ORDERS, SearchConfig, SearchTrainer, Window, policy_loss, to_engine,
)


def small_nets(plans=False):
    torch.manual_seed(0)
    return FastQNetwork(32, 16, 8, plans), ValueNetwork(16, plans)


@pytest.mark.parametrize("plans", [False, True])
def test_networks_match_the_engine(plans):
    policy, value = small_nets(plans)
    assert engine.FULL_DIM == FULL_DIM
    hand = engine.Hand(*engine.deal(4, True), 0)
    nets = to_engine(policy, value)
    with torch.no_grad():
        for _ in range(30):
            actions = torch.from_numpy(hand.actions(plans))
            q = policy(torch.from_numpy(hand.state()[None]), actions, torch.zeros(len(actions), dtype=torch.long))
            np.testing.assert_allclose(hand.q(nets), q.numpy(), atol=1e-4)
            v = value(torch.from_numpy(hand.full_state(plans)[None]))
            np.testing.assert_allclose(hand.value(nets), v.item(), atol=1e-4)
            hand.step(0)


def test_samples_are_consistent():
    data = engine.self_play(to_engine(*small_nets()), 30, 1, depth=None, label_prob=0.5, value_prob=0.5, tau=1.0)
    assert len(data["actions"]) == len(data["index"]) == len(data["targets"]) == len(data["q"])
    assert data["index"].max() + 1 == len(data["states"])
    assert (np.diff(data["index"]) >= 0).all()
    # Played to the end, every label is a real result: 1, 2 or 3 levels either way.
    levels = np.abs(np.concatenate([data["targets"], data["outcomes"]])) * 3
    assert np.isin(np.round(levels, 4), [1, 2, 3]).all()
    window = Window(2)
    window.add(data, "targets")
    states, actions, targets, old, index = window.policy_batch(np.random.default_rng(0), 50)
    assert len(states) == 50 and len(actions) == len(targets) == len(old) == len(index)
    assert index.max() == 49
    # Relabelling suits never changes how many cards a hand holds.
    rows = torch.from_numpy(data["full"].astype(np.int64))
    for order in FULL_ORDERS:
        assert (rows[:, order[: rows.shape[1]]][:, :54].sum(1) == rows[:, :54].sum(1)).all()


def test_plan_inputs_start_without_effect_and_match_python():
    from guandan_rl.core.features import encode_actions
    from guandan_rl.core.game import GuandanHand

    hands, level, leader, known = engine.deal(9, True)
    fast, slow = engine.Hand(hands, level, leader, known, leader & 1), GuandanHand(hands, level, leader, known)
    before = small_nets()
    after = small_nets()
    for net in after:
        net.add_plans()
    before, after = to_engine(*before), to_engine(*after)
    while not slow.done:
        assert (fast.actions(True) == encode_actions(slow, slow.legal_moves(), plans=True)).all()
        np.testing.assert_allclose(fast.q(before), fast.q(after), atol=1e-5)
        np.testing.assert_allclose(fast.value(before), fast.value(after), atol=1e-5)
        pick = len(slow.legal_moves()) // 2
        slow.step(slow.legal_moves()[pick])
        fast.step(pick)


def test_training_against_a_fixed_opponent_labels_only_the_learner():
    nets, weak = to_engine(*small_nets(True)), to_engine(FastQNetwork(16, 8, 8))
    options = {"depth": None, "label_prob": 1.0, "value_prob": 1.0, "tau": 1.0, "look_tau": 1.0, "eps": 0.0}
    alone = engine.self_play(nets, 40, 3, **options)
    paired = engine.self_play(nets, 40, 3, opponent=weak, **options)
    assert alone["full"][:, -1].sum() == 0
    # The last column says the learner is to act; only those decisions carry labels.
    assert paired["full"][:, -1].sum() == len(paired["states"]) < len(paired["full"])
    assert paired["full"].shape[1] == engine.FULL_PLAN_DIM


def test_imitation_and_fixed_opponent_runs(tmp_path):
    threads = torch.get_num_threads()
    shared = {
        "save_dir": str(tmp_path), "minutes": 0.02, "threads": 1, "hidden": 32, "width": 16, "head": 8,
        "value_hidden": 16, "hands_per_iteration": 32, "batch_size": 64, "depth": 2, "eval_deals": 8,
    }
    first = SearchTrainer(SearchConfig(run_name="a", **shared)).train()
    copied = SearchTrainer(SearchConfig(run_name="b", teacher=str(first), teacher_minutes=0.01, **shared)).train()
    rival = SearchTrainer(SearchConfig(run_name="c", init_from=str(copied), opponent=str(first), **shared)).train()
    torch.set_num_threads(threads)
    assert DMCAgent.load(rival).net.config["plans"]


def test_policy_loss_prefers_better_moves():
    logits = torch.zeros(5, requires_grad=True)
    index = torch.tensor([0, 0, 0, 1, 1])
    policy_loss(logits, torch.zeros(5), torch.tensor([1.0, 0.0, -1.0, 0.2, 0.2]), index, 2, 0.01, 0.02).backward()
    grad = logits.grad
    assert grad[0] < 0 < grad[2]  # descent raises the best move's logit and lowers the worst
    assert grad[3:].abs().max() < 1e-6  # equal moves: nothing to learn


@pytest.mark.parametrize("objective", ["policy", "q"])
def test_short_run_saves_a_playable_agent(tmp_path, objective):
    threads = torch.get_num_threads()
    config = SearchConfig(
        run_name="t", save_dir=str(tmp_path), minutes=0.01, threads=1, hidden=32, width=16, head=8, value_hidden=16,
        hands_per_iteration=32, batch_size=64, depth=2, eval_deals=8, objective=objective,
    )
    path = SearchTrainer(config).train()
    torch.set_num_threads(threads)
    agent = DMCAgent.load(path)
    from guandan_rl.core.cards import deal
    from guandan_rl.core.game import GuandanHand

    hand = GuandanHand(deal(np.random.default_rng(0)), 3, 0)
    while not hand.done:
        hand.step(agent.act(hand, Score((3, 3))))
    assert hand.result()[1] in (1, 2, 3)
