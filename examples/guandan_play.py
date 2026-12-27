"""Play Guandan in the terminal: you are P0 and P2 is your partner."""

import argparse

import numpy as np

from guandan_rl.agents import HumanAgent, make_agent
from guandan_rl.core import GuandanMatch
from guandan_rl.core.cards import RANKS, card_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partner", default="heuristic", help="agent name or checkpoint path")
    parser.add_argument("--opponents", default="heuristic", help="agent name or checkpoint path")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    opponent = make_agent(args.opponents)
    agents = [HumanAgent(), opponent, make_agent(args.partner), opponent]
    match = GuandanMatch(np.random.default_rng(args.seed))

    while match.winner is None:
        us, them = (RANKS[x] for x in match.score.levels)
        print(f"\n=== Playing {RANKS[match.score.level]} | us {us}, them {them} ===")
        # In a double tribute both winners return a card; the engine asks 1st place first.
        receivers = iter((match.previous_order or [])[:2])
        game = match.start_hand(lambda *args, seats=receivers: agents[next(seats)].choose_return(*args))
        for t in match.tributes:
            print(f"P{t.giver} pays {card_name(t.card)} to P{t.receiver}, gets {card_name(t.returned)} back")
        while not game.done:
            player = game.current_player
            move = agents[player].act(game, match.score)
            game.step(move)
            print(f"P{player} ({game.cards_left[player]:2d} left): {move}")
        winner, gain = match.finish_hand()
        print(f"Finish: {game.finish_order} -> {'we' if winner == 0 else 'they'} gain {gain}")
    print("\nYou win the match!" if match.winner == 0 else "\nYou lose the match.")


if __name__ == "__main__":
    main()
