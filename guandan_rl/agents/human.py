"""Terminal player."""

from ..core.cards import card_name, cards_from_counts, parse_card, strength
from ..core.game import GuandanHand
from ..core.match import Score
from ..core.moves import PASS_MOVE, Move, interpret
from .base import Agent


class HumanAgent(Agent):
    """Reads moves such as ``9D 9C`` from stdin; empty input passes."""

    name = "human"

    def act(self, game: GuandanHand, score: Score) -> Move:
        held = sorted(cards_from_counts(game.hands[game.current_player]), key=lambda c: (strength(c, game.level), c))
        print("\nYour hand:", " ".join(card_name(c) for c in held))
        while True:
            text = input("Play (blank = pass, ? = list moves): ").strip()
            if text == "?":
                print("\n".join(f"  {m}" for m in game.legal_moves()))
                continue
            try:
                options = [m for m in interpret(map(parse_card, text.split()), game.level) if game.is_legal(m)]
            except ValueError as error:
                print(error)
                continue
            if not options:
                print("Illegal move." if text else "You are leading and cannot pass.")
            elif len(options) == 1 or options[0] == PASS_MOVE:
                return options[0]
            else:
                return max(options, key=lambda m: (m.kind, m.key))  # strongest reading of the wilds

    def choose_return(self, hand, level: int, options: list[int]) -> int:
        print("\nYour hand:", " ".join(card_name(c) for c in cards_from_counts(hand)))
        while True:
            text = input(f"Return a card ({' '.join(map(card_name, options))}): ")
            try:
                card = parse_card(text)
            except ValueError as error:
                print(error)
                continue
            if card in options:
                return card
