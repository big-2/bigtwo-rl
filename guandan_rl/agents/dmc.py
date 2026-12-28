"""Learned Q(state, action) agent."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..core.features import ACTION_DIM, STATE_DIM, encode_actions, encode_state
from ..core.game import GuandanHand
from ..core.match import Score
from ..core.moves import Move
from .base import Agent
from .fast import FastQNetwork


class QNetwork(nn.Module):
    """Scores legal actions. The state is encoded once, however many actions it has."""

    def __init__(self, hidden: int = 512):
        super().__init__()
        self.hidden = hidden
        self.state_net = nn.Sequential(
            nn.Linear(STATE_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
        )
        self.action_net = nn.Linear(ACTION_DIM, hidden // 2)
        self.head = nn.Sequential(
            nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, states: torch.Tensor, actions: torch.Tensor, index: torch.Tensor | None = None) -> torch.Tensor:
        """Return one value per action; ``index`` maps each action to its row in ``states``."""
        encoded = self.state_net(states.float())
        if index is not None:
            encoded = encoded[index]
        return self.head(torch.cat([encoded, self.action_net(actions.float())], dim=-1)).squeeze(-1)


@torch.no_grad()
def greedy_choices(net: QNetwork, states: list[np.ndarray], actions: list[np.ndarray]) -> list[int]:
    """Return the index of the highest-valued action for each state."""
    device = next(net.parameters()).device
    sizes = [len(a) for a in actions]
    index = torch.from_numpy(np.repeat(np.arange(len(sizes)), sizes)).to(device)
    values = net(
        torch.from_numpy(np.stack(states)).to(device), torch.from_numpy(np.concatenate(actions)).to(device), index
    )
    return [int(v.argmax()) for v in np.split(values.cpu().numpy(), np.cumsum(sizes)[:-1])]


class DMCAgent(Agent):
    """Plays the legal move with the highest predicted team return."""

    name = "dmc"

    def __init__(self, net: QNetwork):
        self.net = net.eval()

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "DMCAgent":
        """Load a checkpoint written by either trainer."""
        data = torch.load(path, map_location=device, weights_only=True)
        net = (FastQNetwork(**data["fast"]) if "fast" in data else QNetwork(data["hidden"])).to(device)
        net.load_state_dict(data["model"])
        return cls(net)

    def act(self, game: GuandanHand, score: Score) -> Move:
        return self.act_batch([game], [score])[0]

    def act_batch(self, games: list[GuandanHand], scores: list[Score]) -> list[Move]:
        legal = [g.legal_moves() for g in games]
        chosen = [m[0] for m in legal]
        open_ = [i for i, m in enumerate(legal) if len(m) > 1]
        if open_:
            plans = getattr(self.net, "config", {}).get("plans", False)
            picks = greedy_choices(
                self.net,
                [encode_state(games[i], scores[i]) for i in open_],
                [encode_actions(games[i], legal[i], plans) for i in open_],
            )
            for i, pick in zip(open_, picks, strict=True):
                chosen[i] = legal[i][pick]
        return chosen
