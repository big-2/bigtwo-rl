"""Play full games between any mix of agents and record every decision."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from bigtwo_rl.agents.base_agent import BaseAgent
from bigtwo_rl.agents.view_agent import PlayerView, ViewAgent
from bigtwo_rl.core.action import OFF_PASS, ActionMaskBuilder, BitsetFiveCardEngine, action_to_tuple
from bigtwo_rl.core.bigtwo import ToyBigTwoFullRules
from bigtwo_rl.core.observation import EnhancedObservationBuilder

Move = tuple[int, ...]
MAX_TURNS = 1000


@dataclass
class Turn:
    """One decision, with the true state it was made in (for analysis only)."""

    seat: int
    move: Move
    last: Move | None
    passes: int
    hands: list[list[int]]  # all four hands before the move
    could_play: bool  # had a legal non-pass move
    view: PlayerView


@dataclass
class GameRecord:
    """A finished game."""

    seed: int
    winner: int
    cards_left: list[int]
    turns: list[Turn] = field(default_factory=list)


class Table:
    """Shared rules helpers: turns engine state into views, observations and masks."""

    def __init__(self) -> None:
        self.masker = ActionMaskBuilder(BitsetFiveCardEngine())
        self.obs_builder = EnhancedObservationBuilder()

    def view(self, game: ToyBigTwoFullRules) -> tuple[PlayerView, object]:
        """Return the current player's view and their 13-slot `Hand`."""
        p = game.current_player
        slots = game.get_player_hand(p)
        counts = game.get_player_card_counts()
        last = tuple(sorted(game.get_last_played_cards_encoded())) or None
        first = last is None and all(c == 13 for c in counts)
        ids = self.masker.full_mask_indices(
            slots, list(last or ()), pass_allowed=last is not None, is_first_play=first, has_control=last is None and not first,
        )
        hand = [c for c, played in zip(slots.card, slots.played, strict=True) if not played]
        seen = set(hand)
        for mask, _, _ in game.move_history:
            seen.update(np.flatnonzero(mask).tolist())
        view = PlayerView(
            hand=hand,
            last=last,
            counts=[counts[(p + i) % 4] for i in range(4)],
            legal={tuple(slots.card[s] for s in action_to_tuple(i)): i for i in ids},
            unseen=[c for c in range(52) if c not in seen],
            passes=game.passes_in_row,
            first=first,
        )
        return view, slots

    def observation(self, game: ToyBigTwoFullRules, view: PlayerView, slots: object, legacy: bool = False) -> np.ndarray:
        """Network observation. `legacy` reproduces what pre-fix checkpoints were trained on."""
        leading = view.last is None and not view.first
        return self.obs_builder.build_observation(
            hand=slots,
            current_player=game.current_player,
            player_card_counts=game.get_player_card_counts(),
            last_played_cards=list(view.last or ()),
            passes=view.passes,
            is_first_play=view.first,
            move_history=game.move_history[-5:] if legacy else game.move_history,
            has_control=leading,
            can_pass=(not view.first) if legacy else view.last is not None,
        )


def play_game(agents: Sequence[BaseAgent], seed: int, record: bool = False, table: Table | None = None) -> GameRecord:
    """Play one game. The deal depends only on `seed`; agent randomness is seeded from it too.

    A network agent trained before the memory fix can set `legacy_obs = True` to be shown its old inputs.
    """
    table = table or Table()
    np.random.seed(seed % (2**32))
    random.seed(seed)
    for i, agent in enumerate(agents):
        if hasattr(agent, "rng"):
            agent.rng = random.Random(seed * 4 + i)
    game = ToyBigTwoFullRules(4, track_move_history=True)
    game.reset(seed=seed)
    turns: list[Turn] = []

    for _ in range(MAX_TURNS):
        if game.done:
            break
        seat = game.current_player
        agent = agents[seat]
        view, slots = table.view(game)
        if isinstance(agent, ViewAgent):
            move = agent.choose(view)
            action = view.legal[move]
        else:
            mask = np.zeros(1365, dtype=bool)
            mask[list(view.legal.values())] = True
            obs = table.observation(game, view, slots, legacy=getattr(agent, "legacy_obs", False))
            action = agent.get_action(obs, mask)
            move = tuple(slots.card[s] for s in action_to_tuple(action))
        if record:
            hands = [np.flatnonzero(game.hands[p]).tolist() for p in range(4)]
            turns.append(Turn(seat, move, view.last, view.passes, hands, len(view.legal) > (view.last is not None), view))
        if not game.play_hand_move(seat, [] if action == OFF_PASS else list(action_to_tuple(action))):
            raise RuntimeError(f"{agent.name} made an illegal move {move} on {view.last} (seed {seed})")
    if not game.done:
        raise RuntimeError(f"Game {seed} did not finish in {MAX_TURNS} turns")

    left = game.get_player_card_counts()
    return GameRecord(seed, left.index(0), left, turns)


def win_rate(hero: BaseAgent, opponent: BaseAgent, games: int, first_seed: int = 0) -> tuple[float, float]:
    """(win rate, 95% margin) of one `hero` against three `opponent`s, rotating seats. 0.25 is break-even."""
    table = Table()
    wins = 0
    for i in range(games):
        seats = [opponent] * 4
        seats[i % 4] = hero
        wins += play_game(seats, first_seed + i, table=table).winner == i % 4
    rate = wins / games
    return rate, 1.96 * math.sqrt(rate * (1 - rate) / games)
