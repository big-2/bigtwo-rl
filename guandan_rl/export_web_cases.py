"""Write positions and answers for the web game's engine tests to compare with.

    python -m guandan_rl.export_web_cases models/guandan_v6b/best.pt ../guandan/tests/cases.json
"""

import json
import sys

import numpy as np

from guandan_rl.agents import DMCAgent
from guandan_rl.core.cards import deal
from guandan_rl.core.game import GuandanHand
from guandan_rl.core.match import Score, exchange_tribute
from guandan_rl.core.moves import beats, interpret


def cards(counts) -> list[int]:
    return [int(c) for c in np.repeat(np.arange(54), counts)]


def move(m) -> dict:
    return {"kind": int(m.kind), "key": int(m.key), "cards": [int(c) for c in m.cards]}


def main() -> None:
    model, out = sys.argv[1:3]
    agent, rng, games, picks = DMCAgent.load(model), np.random.default_rng(3), [], []
    for n in range(12):
        hands, level, leader = deal(rng), int(rng.integers(13)), int(rng.integers(4))
        known = np.zeros((4, 54), dtype=np.int8)
        if n % 2:
            leader, swaps = exchange_tribute(hands, [int(p) for p in rng.permutation(4)], level)
            for t in swaps:
                known[t.receiver, t.card] += 1
                known[t.giver, t.returned] += 1
        g = GuandanHand(hands, level, leader, np.minimum(known, hands))
        case = {"level": level, "current": leader, "declarer": leader & 1, "hands": [cards(h) for h in g.hands]}
        case["known"] = [cards(k) for k in np.minimum(known, hands)]
        log = []
        while not g.done:
            m = agent.act(g, Score((level, level), leader & 1))
            log.append({"player": int(g.current_player), "legal": len(g.legal_moves()), "move": move(m)})
            # Random cards from the hand: what may they be declared as, and which of those can be played?
            held = cards(g.hands[g.current_player])
            some = [int(c) for c in rng.choice(held, min(len(held), int(rng.integers(1, 7))), replace=False)]
            same = [c for c in held if c >> 2 == held[0] >> 2 or c == level * 4 + 2]
            for pick in (some, same[: int(rng.integers(1, 11))]):
                found = [(int(x.kind), int(x.key), g.last_move is None or beats(x, g.last_move)) for x in interpret(pick, level)]
                picks.append({"game": n, "ply": len(log) - 1, "cards": pick, "found": sorted(found)})
            g.step(m)
        games.append({"pos": case, "log": log, "order": [int(p) for p in g.finish_order]})
    with open(out, "w") as f:
        json.dump({"games": games, "picks": picks}, f)


if __name__ == "__main__":
    main()
