"""Guandan agents."""

from .base import Agent
from .dmc import DMCAgent, QNetwork
from .human import HumanAgent
from .rules import RULES, RulesAgent
from .scripted import GreedyAgent, HeuristicAgent, RandomAgent

__all__ = [
    "RULES",
    "Agent",
    "DMCAgent",
    "GreedyAgent",
    "HeuristicAgent",
    "HumanAgent",
    "QNetwork",
    "RandomAgent",
    "RulesAgent",
    "make_agent",
]


def make_agent(spec: str, seed: int | None = None) -> Agent:
    """Build an agent from ``random``, ``greedy``, ``heuristic``, ``rules``, ``human`` or a checkpoint path."""
    if spec == "random":
        return RandomAgent(seed)
    simple = {"greedy": GreedyAgent, "heuristic": HeuristicAgent, "rules": RulesAgent, "human": HumanAgent}
    return simple[spec]() if spec in simple else DMCAgent.load(spec)
