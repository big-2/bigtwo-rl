"""Guandan agents."""

from .base import Agent
from .dmc import DMCAgent, QNetwork
from .human import HumanAgent
from .scripted import GreedyAgent, HeuristicAgent, RandomAgent

__all__ = ["Agent", "DMCAgent", "GreedyAgent", "HeuristicAgent", "HumanAgent", "QNetwork", "RandomAgent", "make_agent"]


def make_agent(spec: str, seed: int | None = None) -> Agent:
    """Build an agent from ``random``, ``greedy``, ``heuristic``, ``human`` or a checkpoint path."""
    if spec == "random":
        return RandomAgent(seed)
    simple = {"greedy": GreedyAgent, "heuristic": HeuristicAgent, "human": HumanAgent}
    return simple[spec]() if spec in simple else DMCAgent.load(spec)
