"""Networks built for the Rust engine: most work happens once per state, very little per action."""

import torch
from torch import nn

from ..core.features import ACTION_DIM, NUM_TYPES, STATE_DIM

FULL_DIM = 665  # guandan_engine.FULL_DIM: every player's cards, relative to the player to act
PLAN_DIM = 19  # optional inputs: fewest plays and bombs left in a hand, one-hot
FULL_PLAN_DIM = FULL_DIM + 4 * PLAN_DIM + 1


def widen(layer: nn.Linear, inputs: int) -> nn.Linear:
    """Copy a layer, adding inputs that have no effect yet."""
    out = nn.Linear(inputs, layer.out_features)
    with torch.no_grad():
        out.weight.zero_()
        out.weight[:, : layer.in_features] = layer.weight
        out.bias.copy_(layer.bias)
    return out


class FastQNetwork(nn.Module):
    """Q(state, action) for information the acting player has.

    Layer names follow ``QNetwork`` so both load into the engine. State and action
    encodings are added rather than concatenated, which lets the action side be tiny.
    With ``plans``, each action also says how few plays the remaining hand needs.
    """

    def __init__(self, hidden: int = 512, width: int = 256, head: int = 64, plans: bool = False):
        super().__init__()
        self.config = {"hidden": hidden, "width": width, "head": head, "plans": plans}
        self.state_net = nn.Sequential(
            nn.Linear(STATE_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, width)
        )
        self.action_net = nn.Linear(ACTION_DIM + PLAN_DIM * plans, width)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(width, head), nn.ReLU(), nn.Linear(head, 1))

    def forward(self, states: torch.Tensor, actions: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
        """Return one value per action; ``index`` maps each action to its row in ``states``."""
        encoded = self.state_net(states.float())
        if index is not None:
            encoded = encoded[index]
        return self.head(encoded + self.action_net(actions.float())).squeeze(-1)

    def add_plans(self) -> None:
        """Accept the plan inputs without changing any output."""
        if not self.config["plans"]:
            self.config["plans"] = True
            self.action_net = widen(self.action_net, ACTION_DIM + PLAN_DIM)


class ValueNetwork(nn.Module):
    """Value of a fully visible position for the team to act. Used only to train the Q-network."""

    def __init__(self, hidden: int = 512, plans: bool = False):
        super().__init__()
        self.config = {"hidden": hidden, "plans": plans}
        self.net = nn.Sequential(
            nn.Linear(FULL_PLAN_DIM if plans else FULL_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)
        )

    def forward(self, full: torch.Tensor) -> torch.Tensor:
        """Return one value per row."""
        return self.net(full.float()).squeeze(-1)

    def add_plans(self) -> None:
        """Accept the plan inputs without changing any output."""
        if not self.config["plans"]:
            self.config["plans"] = True
            self.net[0] = widen(self.net[0], FULL_PLAN_DIM)


def suit_order_full(suits: tuple[int, ...]) -> torch.Tensor:
    """Column order that relabels suits in the four card blocks of the full-state features."""
    order = torch.arange(FULL_PLAN_DIM)
    cards = torch.tensor([rank * 4 + suit for rank in range(13) for suit in suits])
    for player in range(4):
        order[player * NUM_TYPES : player * NUM_TYPES + 52] = player * NUM_TYPES + cards
    return order
