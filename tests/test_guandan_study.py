"""Checks on the decision logs behind the strategy charts."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

engine = pytest.importorskip("guandan_engine")

from guandan_rl.agents import GreedyAgent, QNetwork, RulesAgent  # noqa: E402
from guandan_rl.core.moves import BOMB, PASS  # noqa: E402
from guandan_rl.training import evaluate_hands  # noqa: E402

DECISION = {name: 5 * 54 + i for i, name in enumerate(engine.DECISION_META)}
MOVE = {name: i for i, name in enumerate(engine.MOVE_META)}


def hand(*cards: int) -> np.ndarray:
    return np.bincount(cards, minlength=54).astype(np.uint8)


@pytest.fixture(scope="module")
def log() -> dict:
    torch.manual_seed(0)
    weights = {k: v.numpy() for k, v in QNetwork(32).state_dict().items()}
    return engine.study_play(engine.Nets(weights), 200, 5, threads=2, label_prob=0.2, tau=1.0)


def test_plan_examples():
    ace, wild = 12, 50  # playing aces: the ace of hearts is wild
    assert engine.plan(hand(0, 1, 2, 3, 20, 25, 53), ace) == (3, 1)  # 2222, 7, 8, big joker
    assert engine.plan(hand(0, 5, 10, 15, 16), ace) == (1, 0)  # 23456
    assert engine.plan(hand(0, 4, 8, 12, 16), ace) == (0, 1)  # 23456 of diamonds
    assert engine.plan(hand(0, 1, 5, 6, 8, 9), ace) == (1, 0)  # 223344
    assert engine.plan(hand(0, 1, 2, 53, 53), ace) == (1, 0)  # 222 with a joker pair
    assert engine.plan(hand(0, 1, 2, wild), ace) == (0, 1)  # the wild completes a bomb
    assert engine.plan(hand(52, 52, 53, 53, 0), ace) == (1, 1)  # joker bomb and a 2


def test_one_play_removes_at_most_one_from_the_plan(log):
    before = log["decisions"][log["index"]].astype(int)
    before = before[:, DECISION["plays"]] - before[:, DECISION["bombs"]]
    moves = log["moves"].astype(int)
    after = moves[:, MOVE["plays_after"]] - moves[:, MOVE["bombs_after"]]
    kind = moves[:, MOVE["kind"]]
    normal = (kind > PASS) & (kind < BOMB)
    assert normal.sum() > 1000 and (kind >= BOMB).sum() > 50
    assert (after[kind == PASS] == before[kind == PASS]).all()
    assert (after[normal] >= before[normal] - 1).all()


def test_log_is_consistent(log):
    decisions, moves = log["decisions"], log["moves"]
    owner = decisions[log["index"]]
    assert (decisions[:, :54].sum(axis=1) == decisions[:, DECISION["left_me"]]).all()
    # Hands plus played cards make up the full deck.
    assert (sum(decisions[:, i * 54 : i * 54 + 54].astype(int) for i in range(5)) == 2).all()
    chosen = moves[:, MOVE["chosen"]] == 1
    assert (np.bincount(log["index"][chosen], minlength=len(decisions)) == 1).all()
    assert (moves[chosen, MOVE["kind"]] == owner[chosen, DECISION["chosen_kind"]]).all()
    assert np.isin(abs(moves[:, MOVE["margin"]]), (1, 2, 3)).all()
    best = moves[:, MOVE["best_of_kind"]] == 1
    np.testing.assert_allclose(np.bincount(log["index"][best], log["share"][best]), 1, atol=1e-4)
    assert (log["prob"] <= log["share"] + 1e-5).all()
    sign = np.where(decisions[:, DECISION["seat"]] % 2 == 0, 1, -1)
    assert (log["result"] == sign * log["margins"][log["hand_id"]]).all()


def test_charts_run_and_measure_the_logged_difference(tmp_path, capsys):
    path = Path(__file__).parent.parent / "examples" / "guandan_charts.py"
    spec = importlib.util.spec_from_file_location("guandan_charts", path)
    charts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(charts)
    torch.manual_seed(0)
    nets = engine.Nets({k: v.numpy() for k, v in QNetwork(32).state_dict().items()})
    for n in range(2):
        np.savez(tmp_path / f"3_{n:04d}.npz", **engine.study_play(nets, 300, n, threads=2, label_prob=0.2, tau=1.0))
    log = charts.Log(tmp_path, 3)
    assert log.hands == 600 and log.hand.max() < 600
    passing, beating = log.best(log.c["kind"] == PASS), log.best(log.c["normal"])
    # Every option belongs to the decision it is filed under.
    for rows in (passing, beating):
        found = np.flatnonzero(rows >= 0)
        assert (log.c["of"][rows[found]] == found).all()
    both = (passing >= 0) & (beating >= 0)
    gain = (log.c["margin"][beating[both]] - log.c["margin"][passing[both]]).mean()
    log.compare("x", beating, passing, [("all", True)], least=1)
    assert f"| {gain:+.2f} ±" in capsys.readouterr().out
    # The passing player's cards must match the hand they are read from.
    assert (log.cards[:, 3].sum(axis=1) == log.d["left_prev"]).all()
    for section in (
        charts.hand_value,
        charts.mixing,
        charts.leads,
        charts.responses,
        charts.partner,
        charts.bombs,
        charts.signals,
    ):
        section(log)
    assert "nan" not in capsys.readouterr().out.lower()


def test_rules_agent_plays_legally_and_beats_greedy():
    result = evaluate_hands(RulesAgent(), GreedyAgent(), deals=30, seed=2)
    assert result["win_rate"] > 0.75
    weaker = evaluate_hands(RulesAgent(), RulesAgent(without=("plan",)), deals=30, seed=2)
    assert weaker["win_rate"] > 0.75
    with pytest.raises(ValueError, match="Unknown rules"):
        RulesAgent(without=("nonsense",))


def test_plan_cache_does_not_mix_up_hands():
    rng = np.random.default_rng(0)
    hands = [np.bincount(rng.choice(54, 6), minlength=54).clip(0, 2).astype(np.uint8) for _ in range(3000)]
    cases = [(h, level) for h in hands for level in (0, 1, 2, 7)]
    first = [engine.plan(h, level) for h, level in cases]
    order = rng.permutation(len(cases))
    assert all(engine.plan(*cases[i]) == first[i] for i in order)
    # A level only matters through its wild and which cards count as level cards, so without the wild it changes nothing.
    for h in hands:
        if not h[[2, 30]].any():
            assert engine.plan(h, 0) == engine.plan(h, 7)
