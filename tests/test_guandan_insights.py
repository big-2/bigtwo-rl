"""Smoke test for the strategy statistics script."""

import importlib.util
from pathlib import Path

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
    part = insights.simulate((str(path), 40, 3, 0))
    torch.set_num_threads(threads)
    assert len(part["margins"]) == 40
    assert len(part["what_if"]) > 60
    assert all(abs(a) in (1, 2, 3) and abs(b) in (1, 2, 3) for _, _, a, b, _, _ in part["what_if"])
    out = insights.summarise([part, part])
    assert out["hands"] == 80
    assert sum(out["result_mix"].values()) == pytest.approx(1)
