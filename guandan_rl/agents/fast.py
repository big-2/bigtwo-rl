"""Networks built for the Rust engine: most work happens once per state, very little per action."""

import torch
from torch import nn

from ..core.features import ACTION_DIM, NUM_TYPES, STATE_DIM

FULL_DIM = 665  # guandan_engine.FULL_DIM: every player's cards, relative to the player to act


class FastQNetwork(nn.Module):
    """Q(state, action) for information the acting player has.

    Layer names follow ``QNetwork`` so both load into the engine. State and action
    encodings are added rather than concatenated, which lets the action side be tiny.
    """

    def __init__(self, hidden: int = 512, width: int = 256, head: int = 64):
        super().__init__()
        self.config = {"hidden": hidden, "width": width, "head": head}
        self.state_net = nn.Sequential(
            nn.Linear(STATE_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, width)
        )
        self.action_net = nn.Linear(ACTION_DIM, width)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(width, head), nn.ReLU(), nn.Linear(head, 1))

    def forward(self, states: torch.Tensor, actions: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
        """Return one value per action; ``index`` maps each action to its row in ``states``."""
        encoded = self.state_net(states.float())
        if index is not None:
            encoded = encoded[index]
        return self.head(encoded + self.action_net(actions.float())).squeeze(-1)


class ValueNetwork(nn.Module):
    """Value of a fully visible position for the team to act. Used only to train the Q-network."""

    def __init__(self, hidden: int = 512):
        super().__init__()
        self.config = {"hidden": hidden}
        self.net = nn.Sequential(
            nn.Linear(FULL_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)
        )

    def forward(self, full: torch.Tensor) -> torch.Tensor:
        """Return one value per row."""
        return self.net(full.float()).squeeze(-1)


def suit_order_full(suits: tuple[int, ...]) -> torch.Tensor:
    """Column order that relabels suits in the four card blocks of the full-state features."""
    order = torch.arange(FULL_DIM)
    cards = torch.tensor([rank * 4 + suit for rank in range(13) for suit in suits])
    for player in range(4):
        order[player * NUM_TYPES : player * NUM_TYPES + 52] = player * NUM_TYPES + cards
    return order
