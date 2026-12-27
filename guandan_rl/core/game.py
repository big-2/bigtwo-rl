"""One Guandan hand: play from the opening lead until the finishing order is known."""

import numpy as np

from .cards import NUM_TYPES, counts_from_cards
from .moves import PASS, Move, beats, interpret, legal_moves


def team_of(player: int) -> int:
    """Players 0/2 are team 0, players 1/3 are team 1."""
    return player & 1


def partner_of(player: int) -> int:
    return (player + 2) % 4


class GuandanHand:
    """State of a single hand. Turn order is 0, 1, 2, 3."""

    def __init__(self, hands: np.ndarray, level: int, leader: int, known: np.ndarray | None = None):
        """Args:
        hands: (4, 54) card counts.
        level: rank being played (0 = "2" ... 12 = "A").
        leader: player on lead.
        known: (4, 54) cards publicly known to be held by each player (from tribute).

        """
        self.hands = np.array(hands, dtype=np.int8)
        self.level = level
        self.current_player = leader
        self.known = np.zeros((4, NUM_TYPES), dtype=np.int8) if known is None else np.array(known, dtype=np.int8)
        self.played = np.zeros((4, NUM_TYPES), dtype=np.int8)
        self.cards_left = [int(n) for n in self.hands.sum(axis=1)]
        self.last_move: Move | None = None  # move to beat, None when leading
        self.last_player: int | None = None  # who played it
        self.recent: list[Move | None] = [None] * 4  # each player's latest action
        self.passes = 0
        self.finish_order: list[int] = []
        self.done = False
        self._legal: list[Move] | None = None

    def legal_moves(self) -> list[Move]:
        """Canonical legal moves for the current player."""
        if self.done:
            return []
        if self._legal is None:
            self._legal = legal_moves(self.hands[self.current_player].tolist(), self.level, self.last_move)
        return self._legal

    def is_legal(self, move: Move) -> bool:
        """Full rules check, accepting non-canonical card choices."""
        if self.done:
            return False
        if move.kind == PASS:
            return self.last_move is not None and not move.cards
        if (counts_from_cards(move.cards) > self.hands[self.current_player]).any():
            return False
        if not any(m[:2] == move[:2] for m in interpret(move.cards, self.level)):
            return False
        return self.last_move is None or beats(move, self.last_move)

    def step(self, move: Move) -> None:
        """Play ``move`` for the current player."""
        if move not in self.legal_moves() and not self.is_legal(move):
            raise ValueError(f"Illegal move for player {self.current_player}: {move}")
        player = self.current_player
        self.recent[player] = move
        self._legal = None
        if move.kind == PASS:
            self.passes += 1
        else:
            for card in move.cards:
                self.hands[player, card] -= 1
                self.played[player, card] += 1
                if self.known[player, card]:
                    self.known[player, card] -= 1
            self.cards_left[player] -= len(move.cards)
            self.last_move, self.last_player, self.passes = move, player, 0
            if self.cards_left[player] == 0:
                self.finish_order.append(player)
                if self._finish_if_decided():
                    return
        self._advance()

    def _finish_if_decided(self) -> bool:
        order = self.finish_order
        double_down = len(order) == 2 and team_of(order[0]) == team_of(order[1])
        if len(order) < 3 and not double_down:
            return False
        order.extend(p for p in range(4) if p not in order)
        self.done = True
        return True

    def _advance(self) -> None:
        others = sum(1 for p in range(4) if self.cards_left[p] and p != self.last_player)
        if self.passes >= others:
            # Trick over. If the winner has gone out, their partner takes the lead (jie feng).
            winner = self.last_player
            self.current_player = winner if self.cards_left[winner] else partner_of(winner)
            self.last_move = self.last_player = None
            self.passes = 0
            return
        player = (self.current_player + 1) % 4
        while not self.cards_left[player]:
            player = (player + 1) % 4
        self.current_player = player

    def result(self) -> tuple[int, int]:
        """Return (winning team, levels gained): 3 for 1st+2nd, 2 for 1st+3rd, 1 for 1st+4th."""
        if not self.done:
            raise RuntimeError("Hand is not finished")
        winner = self.finish_order[0]
        return team_of(winner), 4 - self.finish_order.index(partner_of(winner))
