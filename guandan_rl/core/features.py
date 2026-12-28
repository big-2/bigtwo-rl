"""State and action features for Q(state, action).

Everything is a small non-negative integer, so batches are stored as uint8.
Seats are relative to the acting player: 1 = next opponent, 2 = partner,
3 = previous opponent. Only information visible to that player is used.
"""

from functools import lru_cache
from itertools import permutations

import numpy as np

from .cards import HEARTS, NUM_KEYS, NUM_TYPES, strength, wild_card
from .game import GuandanHand, team_of
from .match import Score
from .moves import NUM_KINDS, PASS, Move, bomb_tier

_STATE_BLOCKS = {
    "own_cards": NUM_TYPES,
    "unseen_cards": NUM_TYPES,
    "own_strength_counts": NUM_KEYS,
    "unseen_strength_counts": NUM_KEYS,
    "own_wilds": 3,
    "to_beat_cards": NUM_TYPES,
    "to_beat_kind": NUM_KINDS,
    "to_beat_key": NUM_KEYS,
    "to_beat_tier": 10,
    "to_beat_owner": 4,  # nobody, next opponent, partner, previous opponent
    "recent_cards": 3 * NUM_TYPES,
    "recent_pass": 3,
    "played_cards": 3 * NUM_TYPES,
    "known_cards": 3 * NUM_TYPES,  # seen during tribute
    "cards_left": 4 * 28,
    "finish_position": 4 * 3,
    "level": 13,
    "own_team_level": 13,
    "opponent_level": 13,
    "own_team_declares": 1,
    "ace_failures": 2 * 3,
}
_ACTION_BLOCKS = {
    "cards": NUM_TYPES,
    "kind": NUM_KINDS,
    "key": NUM_KEYS,
    "tier": 10,
    "wilds": 3,
    "cards_left": 28,
    "left_strength_counts": NUM_KEYS * 4,  # thermometer: >=1, >=2, >=3, >=4 of each strength
}


def _slices(blocks: dict[str, int]) -> tuple[dict[str, slice], int]:
    out, start = {}, 0
    for name, size in blocks.items():
        out[name] = slice(start, start + size)
        start += size
    return out, start


STATE_SLICES, STATE_DIM = _slices(_STATE_BLOCKS)
ACTION_SLICES, ACTION_DIM = _slices(_ACTION_BLOCKS)
_STATIC_DIM = ACTION_SLICES["cards_left"].start
PLAN_PLAYS, PLAN_BOMBS = 13, 6  # one-hot sizes of the optional plan columns


@lru_cache(maxsize=13)
def _strength_matrix(level: int) -> np.ndarray:
    """(54, 16) matrix mapping card counts to counts per strength key."""
    out = np.zeros((NUM_TYPES, NUM_KEYS), dtype=np.int32)
    for card in range(NUM_TYPES):
        out[card, strength(card, level)] = 1
    return out


@lru_cache(maxsize=200_000)
def _encode_move(move: Move, level: int) -> np.ndarray:
    """Features of a move that do not depend on the hand it is played from."""
    out = np.zeros(_STATIC_DIM, dtype=np.uint8)
    for card in move.cards:
        out[card] += 1
    out[ACTION_SLICES["kind"].start + move.kind] = 1
    if move.kind != PASS:
        out[ACTION_SLICES["key"].start + move.key] = 1
    out[ACTION_SLICES["tier"].start + bomb_tier(move.kind, len(move.cards))] = 1
    out[ACTION_SLICES["wilds"].start + move.cards.count(wild_card(level))] = 1
    out.flags.writeable = False
    return out


def encode_actions(game: GuandanHand, moves: list[Move], plans: bool = False) -> np.ndarray:
    """Return a (len(moves), ACTION_DIM) uint8 array; ``plans`` adds the engine's plays-left columns."""
    level = game.level
    out = np.zeros((len(moves), ACTION_DIM), dtype=np.uint8)
    for i, move in enumerate(moves):
        out[i, :_STATIC_DIM] = _encode_move(move, level)
    left = game.hands[game.current_player].astype(np.int32) - out[:, :NUM_TYPES]
    out[np.arange(len(moves)), ACTION_SLICES["cards_left"].start + left.sum(axis=1)] = 1
    counts = left @ _strength_matrix(level)
    thermometer = counts[:, :, None] >= np.arange(1, 5)
    out[:, ACTION_SLICES["left_strength_counts"]] = thermometer.reshape(len(moves), -1)
    if plans:
        import guandan_engine

        extra = np.zeros((len(moves), PLAN_PLAYS + PLAN_BOMBS), dtype=np.uint8)
        for row, rest in zip(extra, left.astype(np.uint8), strict=True):
            plays, bombs = guandan_engine.plan(rest, level)
            row[min(plays, PLAN_PLAYS - 1)] = row[PLAN_PLAYS + min(bombs, PLAN_BOMBS - 1)] = 1
        out = np.concatenate([out, extra], axis=1)
    return out


def encode_state(game: GuandanHand, score: Score | None = None) -> np.ndarray:
    """Return the acting player's view as a STATE_DIM uint8 vector."""
    me, level = game.current_player, game.level
    score = score or Score(levels=(level, level))
    seats = [(me + i) % 4 for i in range(1, 4)]
    out = np.zeros(STATE_DIM, dtype=np.uint8)
    s = {name: sl.start for name, sl in STATE_SLICES.items()}

    own = game.hands[me]
    unseen = 2 - own - game.played.sum(axis=0)
    matrix = _strength_matrix(level)
    out[STATE_SLICES["own_cards"]] = own
    out[STATE_SLICES["unseen_cards"]] = unseen
    out[STATE_SLICES["own_strength_counts"]] = own @ matrix
    out[STATE_SLICES["unseen_strength_counts"]] = unseen @ matrix
    out[s["own_wilds"] + int(own[wild_card(level)])] = 1

    if game.last_move is None:
        out[s["to_beat_owner"]] = 1
    else:
        move = game.last_move
        for card in move.cards:
            out[s["to_beat_cards"] + card] += 1
        out[s["to_beat_kind"] + move.kind] = 1
        out[s["to_beat_key"] + move.key] = 1
        out[s["to_beat_tier"] + bomb_tier(move.kind, len(move.cards))] = 1
        out[s["to_beat_owner"] + (game.last_player - me) % 4] = 1

    for i, seat in enumerate(seats):
        recent = game.recent[seat]
        if recent is not None:
            for card in recent.cards:
                out[s["recent_cards"] + i * NUM_TYPES + card] += 1
            out[s["recent_pass"] + i] = recent.kind == PASS
    out[STATE_SLICES["played_cards"]] = game.played[seats].reshape(-1)
    out[STATE_SLICES["known_cards"]] = game.known[seats].reshape(-1)

    for i in range(4):
        seat = (me + i) % 4
        out[s["cards_left"] + i * 28 + game.cards_left[seat]] = 1
        if seat in game.finish_order[:3]:
            out[s["finish_position"] + i * 3 + game.finish_order.index(seat)] = 1

    mine = team_of(me)
    out[s["level"] + level] = 1
    for t, block in ((mine, "own_team_level"), (1 - mine, "opponent_level")):
        out[s[block] + score.levels[t]] = 1
    out[s["own_team_declares"]] = score.declarer == mine
    out[s["ace_failures"] + min(score.ace_failures[mine], 2)] = 1
    out[s["ace_failures"] + 3 + min(score.ace_failures[1 - mine], 2)] = 1
    return out


def _suit_index(
    slices: dict[str, slice], size: int, card_blocks: tuple[str, ...], suits: tuple[int, ...]
) -> np.ndarray:
    """Column order that relabels suits in every 54-card block."""
    index = np.arange(size)
    cards = np.arange(NUM_TYPES)
    cards[:52] = [rank * 4 + suit for rank in range(13) for suit in suits]
    for name in card_blocks:
        for start in range(slices[name].start, slices[name].stop, NUM_TYPES):
            index[start : start + NUM_TYPES] = start + cards
    return index


_STATE_CARD_BLOCKS = ("own_cards", "unseen_cards", "to_beat_cards", "recent_cards", "played_cards", "known_cards")
# Hearts are special (the wild), but the other three suits are interchangeable.
SUIT_PERMUTATIONS = [
    (
        _suit_index(STATE_SLICES, STATE_DIM, _STATE_CARD_BLOCKS, suits),
        _suit_index(ACTION_SLICES, ACTION_DIM, ("cards",), suits),
    )
    for suits in permutations(range(4))
    if suits[HEARTS] == HEARTS
]
