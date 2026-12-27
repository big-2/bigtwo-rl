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


def small_nets():
    torch.manual_seed(0)
    return FastQNetwork(32, 16, 8), ValueNetwork(16)


def test_networks_match_the_engine():
    policy, value = small_nets()
    assert engine.FULL_DIM == FULL_DIM
    hand = engine.Hand(*engine.deal(4, True), 0)
    nets = to_engine(policy, value)
    with torch.no_grad():
        for _ in range(30):
            actions = torch.from_numpy(hand.actions())
            q = policy(torch.from_numpy(hand.state()[None]), actions, torch.zeros(len(actions), dtype=torch.long))
            np.testing.assert_allclose(hand.q(nets), q.numpy(), atol=1e-4)
            v = value(torch.from_numpy(hand.full_state()[None]))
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
        assert (rows[:, order][:, :54].sum(1) == rows[:, :54].sum(1)).all()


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
