"""Agent interface."""

from abc import ABC, abstractmethod

import numpy as np

from ..core.game import GuandanHand
from ..core.match import Score, default_return
from ..core.moves import Move


class Agent(ABC):
    """Chooses a legal move for ``game.current_player``.

    Agents receive the full game object, but must only use the acting player's
    cards and public information.
    """

    name = "agent"

    @abstractmethod
    def act(self, game: GuandanHand, score: Score) -> Move:
        """Return one legal move."""

    def act_batch(self, games: list[GuandanHand], scores: list[Score]) -> list[Move]:
        """Choose moves for many independent games; override to batch inference."""
        return [self.act(g, s) for g, s in zip(games, scores, strict=True)]

    def choose_return(self, hand: np.ndarray, level: int, options: list[int]) -> int:
        """Choose the card handed back after receiving tribute."""
        return default_return(hand, level, options)
