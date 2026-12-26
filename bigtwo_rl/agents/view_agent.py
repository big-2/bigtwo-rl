"""Agents that reason over cards directly instead of the 412-dim observation."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .base_agent import BaseAgent


@dataclass
class PlayerView:
    """Everything one player is allowed to know. Never contains opponents' cards.

    Seats are relative: index 0 is the player to move, 1 the next player, and so on.
    """

    hand: list[int]
    last: tuple[int, ...] | None
    counts: list[int]
    legal: dict[tuple[int, ...], int]  # move -> action id
    unseen: list[int] = field(default_factory=list)
    passes: int = 0
    first: bool = False


class ViewAgent(BaseAgent):
    """Base class for agents that choose from a `PlayerView`."""

    @abstractmethod
    def choose(self, view: PlayerView) -> tuple[int, ...]:
        """Return a move from `view.legal`."""

    def get_action(self, observation: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        """Not available: the 412-dim observation does not contain the full card record."""
        raise NotImplementedError(f"{type(self).__name__} plays from a PlayerView; use bigtwo_rl.evaluation.play_game")

    def reset(self) -> None:
        """No per-game state."""
