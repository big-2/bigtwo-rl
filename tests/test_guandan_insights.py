"""Smoke test for the strategy statistics script."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from guandan_rl.agents import QNetwork

SPEC = importlib.util.spec_from_file_location(
    "guandan_insights", Path(__file__).parent.parent / "examples" / "guandan_insights.py"
)
insights = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(insights)


def test_simulate_and_summarise(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "net.pt"
    torch.save({"model": QNetwork(32).state_dict(), "hidden": 32}, path)
    threads = torch.get_num_threads()
    part = insights.simulate((str(path), 40, 3, 0, []))
    torch.set_num_threads(threads)
    assert len(part["margins"]) == 40
    assert len(part["what_if"]) > 60
    assert all(abs(a) in (1, 2, 3) and abs(b) in (1, 2, 3) for _, _, a, b, _, _ in part["what_if"])
    out = insights.summarise([part, part])
    assert out["hands"] == 80
    assert sum(out["result_mix"].values()) == pytest.approx(1)


def test_turns_needed():
    hand = np.zeros(54, dtype=np.int8)
    hand[[0, 1, 2, 3]] = 1  # four 2s: one bomb
    hand[[20, 25, 53]] = 1  # a 7, an 8 and a big joker: three singles
    assert insights.turns_needed(hand, 12) == (3, 1)
    assert hand.sum() == 7  # input untouched


def test_only_filters_questions(tmp_path):
    path = tmp_path / "net.pt"
    torch.save({"model": QNetwork(32).state_dict(), "hidden": 32}, path)
    threads = torch.get_num_threads()
    part = insights.simulate((str(path), 20, 5, 0, ["bomb partner"]))
    torch.set_num_threads(threads)
    assert {row[0] for row in part["what_if"]} == {"bomb partner vs pass"}
