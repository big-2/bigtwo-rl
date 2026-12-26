"""Record search self-play decisions as training data for `train_strategic.py`.

Usage: python examples/make_search_games.py --games 2000 --out data/search_0.npz --seed 0
Run several with different seeds to use more cores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bigtwo_rl.agents import SearchAgent
from bigtwo_rl.core.action import action_to_tuple
from bigtwo_rl.core.bigtwo import ToyBigTwoFullRules
from bigtwo_rl.evaluation import Table

TEMPERATURE = 0.03  # soft targets: moves within a few % win chance share the weight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--deals", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--explore", type=float, default=0.1, help="chance of playing a random move (recorded target is unchanged)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    agent = SearchAgent(args.deals, seed=args.seed)
    table = Table()
    obs, masks, probs, values = [], [], [], []
    for _ in range(args.games):
        game = ToyBigTwoFullRules(4, track_move_history=True)
        game.reset(seed=int(rng.integers(2**31, 2**32)))  # disjoint from evaluation seeds
        start, seats = len(obs), []
        while not game.done:
            view, slots = table.view(game)
            if len(view.legal) == 1:
                move = next(iter(view.legal))
            else:
                scores = agent.evaluate(view)
                move = max(scores, key=lambda m: (scores[m], len(m)))
                weights = np.exp((np.array(list(scores.values())) - scores[move]) / TEMPERATURE)
                target = np.zeros(1365, np.float16)
                target[[view.legal[m] for m in scores]] = weights / weights.sum()
                mask = np.zeros(1365, bool)
                mask[list(view.legal.values())] = True
                obs.append(table.observation(game, view, slots).astype(np.int8))
                masks.append(np.packbits(mask))
                probs.append(target)
                seats.append(game.current_player)
                if rng.random() < args.explore:
                    move = list(view.legal)[rng.integers(len(view.legal))]
            action = view.legal[move]
            game.play_hand_move(game.current_player, list(action_to_tuple(action)))
        # same scale as DefaultReward so PPO can fine-tune the value head
        left = game.get_player_card_counts()
        values += [_reward(left[s]) for s in seats]
        assert len(values) - start == len(obs) - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, obs=np.array(obs), masks=np.array(masks), probs=np.array(probs), values=np.array(values, np.float32))
    print(f"{len(obs)} decisions from {args.games} games -> {args.out}")


def _reward(cards_left: int) -> float:
    from bigtwo_rl.training.rewards import DefaultReward

    return DefaultReward().game_reward(0, 0 if cards_left == 0 else 1, cards_left)


if __name__ == "__main__":
    main()
