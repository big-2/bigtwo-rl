"""Turn solved endgames (examples/guandan_endgames.py) into tables: what each habit gains or costs.

For every hand the player to act might hold, the solver gives the value of each move against equilibrium play.
A habit's edge is the value of the best move that follows it minus the best move that does not, over hands that
have both. Each endgame counts once, however many hands it has.
"""

import argparse
from collections import defaultdict

import numpy as np

SINGLE, PAIR, TRIPLE, FULL_HOUSE, BOMB = 1, 2, 3, 4, 8
SEATS = {1: "the next opponent", 2: "your partner", 3: "the previous opponent"}


class Table:
    """Collects (spot, weight, edge) samples per habit."""

    def __init__(self):
        self.samples: dict[tuple[str, str], list[tuple[int, float, float]]] = defaultdict(list)

    def add(self, section: str, name: str, at: tuple[int, float], values, yes, no=None) -> None:
        yes = np.asarray(yes, dtype=bool)
        no = ~yes if no is None else np.asarray(no, dtype=bool)
        if yes.any() and no.any():
            self.samples[section, name].append((*at, values[yes].max() - values[no].max()))

    def summary(self, key: tuple[str, str]) -> tuple[float, float, float, float, int]:
        """Mean edge, its standard error, share of hands better and worse, number of endgames."""
        if key not in self.samples:
            return np.nan, np.nan, np.nan, np.nan, 0
        spot, weight, edge = np.array(self.samples[key]).T
        _, spot = np.unique(spot, return_inverse=True)
        total = np.bincount(spot, weight)
        mean = np.bincount(spot, weight * edge) / total
        better, worse = ((np.bincount(spot, weight * x) / total).mean() for x in (edge > 0.01, edge < -0.01))
        return mean.mean(), mean.std() / np.sqrt(len(mean)), better, worse, len(mean)


def compare(blind: Table, reading: Table, min_spots: int) -> list[str]:
    """Habits side by side for the two beliefs. "Holds" means clearly the same sign under both."""
    out, last = [], None
    for key in sorted(blind.samples):
        a, b = blind.summary(key), reading.summary(key)
        if min(a[4], b[4]) < min_spots:
            continue
        if key[0] != last:
            last = key[0]
            out += ["", f"### {last}", ""]
            out += ["| Habit | Edge, no reads | Edge, perfect reads | Better / worse, no reads | Better / worse, perfect reads "
                    "| Holds in both | Endgames |", "| --- | --- | --- | --- | --- | --- | --- |"]
        holds = a[0] * b[0] > 0 and all(abs(x[0]) > 2 * x[1] for x in (a, b))
        out.append(
            f"| {key[1]} | {a[0]:+.2f} ± {a[1]:.2f} | {b[0]:+.2f} ± {b[1]:.2f} | {a[2]:.0%} / {a[3]:.0%} "
            f"| {b[2]:.0%} / {b[3]:.0%} | {'yes' if holds else 'no'} | {a[4]} / {b[4]} |"
        )
    return out


def extremes(kinds, keys, kind: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Masks of the highest and lowest move of one kind."""
    of = np.flatnonzero(kinds == kind)
    if len(of) < 2:
        return None
    high, low = np.zeros(len(kinds), dtype=bool), np.zeros(len(kinds), dtype=bool)
    high[of[keys[of].argmax()]] = low[of[keys[of].argmin()]] = True
    return high, low


def study(table: Table, moves: np.ndarray, spot: np.ndarray, at: tuple[int, float]) -> None:
    """Record every habit that applies to one hand."""
    kinds, keys, sizes, values = moves[:, 3].astype(int), moves[:, 4].astype(int), moves[:, 5].astype(int), moves[:, 7]
    current, table_kind, last_player = (int(spot[i]) for i in (217, 222, 225))
    after, partner, before = (int(spot[218 + (current + k) % 4]) for k in (1, 2, 3))
    singles = extremes(kinds, keys, SINGLE)
    if table_kind == 0:
        if BOMB > kinds.max():
            table.add("Leading: which play", "the longest play", at, values, sizes == sizes.max())
        for kind, name in ((PAIR, "a pair"), (TRIPLE, "a triple"), (FULL_HOUSE, "a full house")):
            table.add("Leading: which play", f"{name} rather than a single", at, values, kinds == kind, kinds == SINGLE)
        table.add("Leading: which play", "a bomb rather than anything else", at, values, kinds >= BOMB)
        section = "Leading: playing the size that lets someone out"
        for n, name in ((1, "a single"), (2, "a pair"), (3, "a triple")):
            if after == n:
                table.add(section, f"{name}, next opponent has {n}", at, values, sizes == n)
            elif before == n:
                table.add(section, f"{name}, only the previous opponent has {n}", at, values, sizes == n)
            elif partner == n:
                table.add(section, f"{name}, only your partner has {n}", at, values, sizes == n)
        if singles:
            section = "Leading a single: highest rather than lowest"
            if after or before:
                fewest = min(n for n in (after, before) if n)
                table.add(section, f"closest opponent has {fewest if fewest < 4 else '4+'}", at, values, *singles)
            if partner == 1:
                table.add(section, "partner has 1", at, values, *singles)
        return
    who = (last_player - current) % 4
    left = (None, after, partner, before)[who]
    shown = "is out" if left == 0 else f"has {left if left < 4 else '4+'}"
    table.add("Following: passing", f"on {SEATS[who]}'s play, who {shown}", at, values, kinds == 0)
    table.add("Following: bombing", f"{SEATS[who]}'s play, rather than anything else", at, values, kinds >= BOMB)
    if singles:
        name = f"next opponent {'is out' if after == 0 else f'has {after}' if after < 4 else 'has 4+'}"
        table.add("Beating a single: highest rather than lowest", name, at, values, *singles)


def own_hand(own: np.ndarray, spot: np.ndarray) -> bool:
    """Whether ``own`` is the hand really held, up to suits."""
    level, held = int(spot[216]), spot[int(spot[217]) * 54 :][:54]

    def ranks(x: np.ndarray) -> list[int]:
        return [*x[:52].reshape(13, 4).sum(axis=1), x[52], x[53], x[level * 4 + 2]]

    return ranks(own.astype(int)) == ranks(held.astype(int))


def load(paths: list[str], max_gain: float) -> tuple[Table, np.ndarray, np.ndarray]:
    """Read solved endgames: habits, certificates, and what each checkpoint's choice cost with the real hand."""
    table, proofs, costs, base = Table(), [], [], 0
    for path in paths:
        data = {k: v for k, v in np.load(path).items()}
        rows, good = data["rows"], data["proofs"][:, 0, 1:5].max(axis=1) <= max_gain
        proofs.append(data["proofs"][good])
        starts = np.flatnonzero(np.r_[True, (rows[1:, :2] != rows[:-1, :2]).any(axis=1)])
        for a, b in zip(starts, np.r_[starts[1:], len(rows)], strict=True):
            i, moves = int(rows[a, 0]), rows[a:b]
            if not good[i]:
                continue
            if moves[0, 2] > 1e-6:
                study(table, moves, data["spots"][i], (base + i, moves[0, 2]))
            if own_hand(data["own"][a], data["spots"][i]):
                costs.append([moves[:, 7].max() - moves[moves[:, c].argmax(), 7] for c in range(8, moves.shape[1])])
        base += len(good)
    return table, np.concatenate(proofs), np.array(costs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blind", nargs="+", required=True, help="files solved with --uniform")
    parser.add_argument("--reading", nargs="+", required=True, help="files solved with exact beliefs")
    parser.add_argument("--names", nargs="*", default=[], help="names of the checked checkpoints, in order")
    parser.add_argument("--out", default="docs/guandan_endgames.md")
    parser.add_argument("--min-spots", type=int, default=30)
    parser.add_argument("--max-gain", type=float, default=0.011, help="drop endgames not solved this well")
    args = parser.parse_args()
    sets = {"no reads": load(args.blind, args.max_gain), "perfect reads": load(args.reading, args.max_gain)}
    lines = [
        "# Solved endgames", "",
        "Generated by `examples/guandan_endgames.py` and `examples/guandan_endgame_report.py`.", "",
        "Endgames from self-play, each solved twice:",
        "- **No reads**: every deal of the unseen cards is equally likely.",
        "- **Perfect reads**: deals are weighted by exactly how well they explain every earlier play. Against a known",
        "  agent this nearly reveals the cards, far beyond what a person can do.", "",
        "People are somewhere in between, so trust what holds in both. Edges are in levels (a hand is worth 1 to 3),",
        "against equilibrium play.", "",
        "## How good each strategy is", "",
        "*Gain* is the most any one player could win by changing only their own play, computed exactly.", "",
        "| Beliefs | Strategy | Endgames | Average gain | Gain below 0.01 | Largest gain |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for belief, (_, proof, _) in sets.items():
        names = ["equilibrium", "equilibrium, never mixing", *args.names]
        names += [f"checkpoint {i - 1}" for i in range(len(names), proof.shape[1])]
        for i, name in enumerate(names):
            gain = proof[:, i, 1:5].max(axis=1)
            lines.append(
                f"| {belief} | {name} | {len(gain):,} | {gain.mean():.4f} | {(gain < 0.01).mean():.1%} | {gain.max():.3f} |"
            )
    lines += ["", "| Beliefs | Agent | Best move, hands really held | Average cost of its choice |", "| --- | --- | --- | --- |"]
    for belief, (_, _, costs) in sets.items():
        for name, cost in zip(names[2:], costs.T, strict=True):
            lines.append(f"| {belief} | {name} | {(cost < 0.01).mean():.1%} | {cost.mean():.3f} |")
    tables = [x[0] for x in sets.values()]
    lines += ["", "## What each habit gains or costs", *compare(*tables, args.min_spots)]
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
