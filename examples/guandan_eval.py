"""Compare two agents. Specs: random, greedy, heuristic, rules, or a checkpoint path."""

import argparse
import json

from guandan_rl.agents import make_agent
from guandan_rl.training import evaluate_hands, evaluate_matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent")
    parser.add_argument("opponent")
    parser.add_argument("--deals", type=int, default=500, help="duplicate deals (each played twice)")
    parser.add_argument("--matches", type=int, default=100, help="full matches from 2 to A")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    agent, opponent = make_agent(args.agent, args.seed), make_agent(args.opponent, args.seed + 1)
    out = {}
    if args.deals:
        out |= evaluate_hands(agent, opponent, args.deals, args.seed)
    if args.matches:
        out |= evaluate_matches(agent, opponent, args.matches, args.seed)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
