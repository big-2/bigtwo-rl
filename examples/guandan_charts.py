"""Strategy charts from the decision logs written by guandan_study.py.

Each row compares two options that were both played to the end in the same deals:
  play    how often the agent uses the first option when it is available
  levels  average gain of the first option over the second, in levels per hand (standard error by hand)
  win     change in the chance of winning the hand, in points
"""

import argparse
from pathlib import Path

import guandan_engine as engine
import numpy as np

from guandan_rl.core.moves import BOMB, FULL_HOUSE, KIND_NAMES, PAIR, PASS, SINGLE, STRAIGHT_FLUSH, TRIPLE

PARTNER = 2
LEFT = ((1, "1"), (2, "2"), (3, "3-5"), (6, "6-10"), (11, "11-15"), (16, "16-20"), (21, "21-27"))
KEYS = ((0, "2-5"), (4, "6-9"), (8, "T-Q"), (11, "K-A"), (13, "level"), (14, "small joker"), (15, "big joker"))
STAGE = ((1, "1-5"), (6, "6-10"), (11, "11-20"), (21, "21-27"))
SEATS = (("next opponent", "next", 1), ("partner", "partner", 2), ("last opponent", "prev", 3))


class Log:
    """All batches of one seed: ``d`` holds decision columns, ``c`` candidate-move columns."""

    def __init__(self, folder: Path, seed: int, limit: int | None = None):
        parts, decisions, hands = [], 0, 0
        for path in sorted(folder.glob(f"{seed}_*.npz"))[:limit]:
            with np.load(path) as file:
                part = dict(file)
            part["index"] = part["index"].astype(np.int64) + decisions
            part["hand_id"] = part["hand_id"].astype(np.int64) + hands
            decisions, hands = decisions + len(part["hand_id"]), hands + len(part["margins"])
            parts.append(part)
        if not parts:
            raise SystemExit(f"No batches for seed {seed} in {folder}")
        data = {k: np.concatenate([p.pop(k) for p in parts]) for k in list(parts[0])}
        self.n, self.hands = decisions, hands
        self.cards = data["decisions"][:, :270].reshape(-1, 5, 54)  # own, next, partner, previous, played
        self.d = {k: data["decisions"][:, 270 + i].astype(np.int16) for i, k in enumerate(engine.DECISION_META)}
        self.c = {k: data["moves"][:, i].astype(np.int16) for i, k in enumerate(engine.MOVE_META)}
        self.c |= {"of": data["index"], "prob": data["prob"], "share": data["share"]}
        self.hand, self.deals, self.margins = data["hand_id"], data["deals"], data["margins"]
        d, c, of = self.d, self.c, self.c["of"]
        d["net"], c["net"] = d["plays"] - d["bombs"], c["plays_after"] - c["bombs_after"]
        d["lead"] = d["kind"] == PASS
        d["enemy"] = (d["owner"] == 1) | (d["owner"] == 3)
        d["owner_left"] = np.select([d["owner"] == i for _, _, i in SEATS], [d[f"left_{s}"] for _, s, _ in SEATS], 0)
        c["normal"], c["bomb"] = (c["kind"] > PASS) & (c["kind"] < BOMB), c["kind"] >= BOMB
        c["change"] = c["net"] - d["net"][of]
        least = np.full(self.n, 99)
        np.minimum.at(least, of, np.where(c["kind"] > PASS, c["net"], 99))
        c["extra"] = c["net"] - least[of]  # plays added compared with the most efficient move
        ranks = self.cards[:, 0, :52].reshape(-1, 13, 4).sum(axis=2).astype(np.int16)
        row, level = np.arange(self.n), d["level"].astype(np.int64)
        d["wilds"] = self.cards[row, 0, level * 4 + 2].astype(np.int16)
        ranks[row, level] -= d["wilds"]
        self.keys = np.zeros((self.n, 16), dtype=np.int16)  # own cards by strength, wilds excluded
        self.keys[:, :13] = ranks
        self.keys[:, 13], self.keys[row, level] = ranks[row, level], 0
        self.keys[:, 14:] = self.cards[:, 0, 52:]
        c["held"] = self.keys[of, c["key"].clip(0, 15)]  # natural cards held of the rank played

    def best(self, mask: np.ndarray) -> np.ndarray:
        """Per decision, the candidate in ``mask`` the agent likes most (-1 if none)."""
        rows = np.flatnonzero(mask)
        rows = rows[np.argsort(self.c["prob"][rows], kind="stable")]
        out = np.full(self.n, -1)
        out[self.c["of"][rows]] = rows
        return out

    def share(self, mask: np.ndarray) -> np.ndarray:
        """Per decision, how often the agent plays any kind of move in ``mask``."""
        rows = mask & (self.c["best_of_kind"] == 1)
        return np.bincount(self.c["of"][rows], self.c["share"][rows], self.n)

    def compare(self, title: str, a, b, groups, where=True, play=None, least: int = 400) -> None:
        """Print a table of option ``a`` against ``b``; ``groups`` lists (label, decision mask)."""
        both = (a >= 0) & (b >= 0) & (a != b) & where
        rows = []
        for label, group in groups:
            i = np.flatnonzero(both & group)
            if len(i) < least:
                continue
            x, y = self.c["margin"][a[i]].astype(float), self.c["margin"][b[i]].astype(float)
            gain = x - y
            error = np.sqrt((np.bincount(self.hand[i], gain - gain.mean()) ** 2).sum()) / len(i)
            freq = f"{play[i].mean():.0%}" if play is not None else ""
            win = ((x > 0).mean() - (y > 0).mean()) * 100
            rows.append(f"| {label} | {freq} | {gain.mean():+.2f} ± {error:.2f} | {win:+.1f} | {len(i):,} |")
        if rows:
            print(f"\n**{title}**\n\n| | Play | Levels | Win | n |\n|---|---|---|---|---|", *rows, sep="\n")


def bins(x: np.ndarray, edges, stop: int = 99) -> list[tuple[str, np.ndarray]]:
    """Label ranges of ``x`` given (first value, label) pairs."""
    ends = [e for e, _ in edges[1:]] + [stop]
    return [(label, (x >= a) & (x < b)) for (a, label), b in zip(edges, ends, strict=True)]


def values(x: np.ndarray, wanted, text: str = "{}") -> list[tuple[str, np.ndarray]]:
    return [(text.format(v), x == v) for v in wanted]


def hand_value(log: Log, sample: int = 100_000) -> None:
    """Result by the shape of the starting hand."""
    print("\n## Starting hands")
    deals = log.deals[:sample]
    n = len(deals)
    shape = np.array(
        [[engine.plan(row[p * 54 : p * 54 + 54].copy(), int(row[216])) for p in range(4)] for row in deals]
    )
    result = log.margins[:n, None] * np.array([1.0, -1, 1, -1])
    first = deals[:, 219, None] == np.arange(4)
    print("\nWin chance / chance to go out first, by plays (rows) and bombs (columns)\n\n| Plays | 0 | 1 | 2 | 3 |")
    print("|---|---|---|---|---|")
    for plays in range(4, 11):
        cells = []
        for bombs in range(4):
            m = (shape[..., 0] == plays) & (shape[..., 1] == bombs)
            cells.append(f"{(result[m] > 0).mean():.0%} / {first[m].mean():.0%}" if m.sum() >= 300 else "")
        print(f"| {plays} |", " | ".join(cells), "|")
    hands = deals[:, :216].reshape(n, 4, 54).astype(int)
    level = deals[:, 216].astype(int)
    wild = np.stack([hands[np.arange(n), p, level * 4 + 2] for p in range(4)], axis=1)
    team = lambda x: x[:, 0] + x[:, 2] - x[:, 1] - x[:, 3]  # noqa: E731
    names = ("one fewer play", "bomb", "big joker", "small joker", "wild", "opening lead")
    x = np.column_stack(
        [
            -team(shape[..., 0]),
            team(shape[..., 1]),
            team(hands[..., 53]),
            team(hands[..., 52]),
            team(wild),
            np.where(deals[:, 217] % 2 == 0, 1, -1),
        ]
    ).astype(float)
    print("\n| One more on your team | Levels | Win |\n|---|---|---|")
    gram, fits = np.linalg.inv(x.T @ x), []
    for y in (log.margins[:n].astype(float), (log.margins[:n] > 0) * 100.0 - 50):
        beta = gram @ x.T @ y
        fits.append((beta, np.sqrt(np.diag(gram) * (y - x @ beta).var())))
    for i, name in enumerate(names):
        print(f"| {name} | {fits[0][0][i]:+.2f} ± {fits[0][1][i]:.2f} | {fits[1][0][i]:+.1f} |")


def mixing(log: Log) -> None:
    """Whether moves the agent mixes between are worth the same."""
    print(
        "\n## How close are the agent's mixed choices?\n\n| Agent plays it | Levels vs its favourite | n |\n|---|---|---|"
    )
    c = log.c
    top = log.best(c["rank"] == 0)
    loss = (c["margin"] - c["margin"][top[c["of"]]]).astype(float)
    edges = (0, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
    for a, b in zip(edges, edges[1:], strict=False):
        m = (c["prob"] >= a) & (c["prob"] < b) & (c["rank"] > 0)
        if m.any():
            print(f"| {a:.1%}-{b:.1%} | {loss[m].mean():+.3f} ± {loss[m].std() / m.sum() ** 0.5:.3f} | {m.sum():,} |")
    print(
        "\nCost of moves that add plays, against the agent's favourite\n\n| Plays added | Leading | Beating an opponent |\n|---|---|---|"
    )
    lead, enemy = log.d["lead"][c["of"]], log.d["enemy"][c["of"]]
    for extra in range(5):
        m = c["normal"] & (c["extra"] == extra)
        cells = [f"{loss[m & s].mean():+.2f}" if (m & s).any() else "" for s in (lead, enemy)]
        print(f"| {extra} |", " | ".join(cells), "|")


def leads(log: Log) -> None:
    print("\n## Leading")
    d, c = log.d, log.c
    lead, normal, keep = d["lead"], c["normal"], c["normal"] & (c["extra"] == 0)
    stage = bins(d["left_me"], STAGE)
    mix = np.stack([log.share(c["kind"] == k) for k in range(11)], axis=1)
    print("\nWhat the agent leads, by cards left\n\n| Cards | " + " | ".join(KIND_NAMES[1:BOMB]) + " | any bomb |")
    print("|---" * 9 + "|")
    for label, m in stage:
        if not (lead & m).any():
            continue
        row = mix[lead & m].mean(axis=0)
        print(f"| {label} |", " | ".join(f"{v:.0%}" for v in [*row[1:BOMB], row[BOMB:].sum()]), "|")
    best = {k: log.best(keep & (c["kind"] == k)) for k in range(1, BOMB)}
    for label, m in stage[1:]:
        print(f"\nShape against shape with {label} cards, both keeping the plan (row minus column)\n")
        print("| | " + " | ".join(KIND_NAMES[1:BOMB]) + " |\n" + "|---" * 8 + "|")
        for a in range(1, BOMB):
            cells = []
            for b in range(1, BOMB):
                i = np.flatnonzero((best[a] >= 0) & (best[b] >= 0) & lead & m) if a != b else []
                gain = c["margin"][best[a][i]] - c["margin"][best[b][i]] if len(i) >= 1000 else None
                cells.append("" if gain is None else f"{gain.mean():+.2f}")
            print(f"| {KIND_NAMES[a]} |", " | ".join(cells), "|")
    for kind, name in ((SINGLE, "single"), (PAIR, "pair"), (TRIPLE, "triple"), (FULL_HOUSE, "full house")):
        mine = keep & (c["kind"] == kind)
        low = np.full(log.n, 99)
        np.minimum.at(low, c["of"][mine], c["key"][mine])
        lowest = log.best(mine & (c["key"] == low[c["of"]]))
        for a, b, label in ((4, 8, "6-9"), (8, 11, "T-Q"), (11, 13, "K-A"), (13, 14, "level"), (14, 16, "joker")):
            other = log.best(mine & (c["key"] >= a) & (c["key"] < b) & (c["key"] > low[c["of"]]))
            log.compare(f"Lead a {name} of {label} instead of your lowest", other, lowest, stage, lead)
    jokers = log.keys[:, 14:].sum(axis=1)
    rest = log.best(keep & (c["kind"] != SINGLE))
    for label, m in stage:
        log.compare(
            f"Lead a single vs another shape, {label} cards, by jokers held",
            best[SINGLE],
            rest,
            [("none", jokers == 0), ("1", jokers == 1), ("2+", jokers >= 2)],
            lead & m,
            mix[:, SINGLE],
        )
    log.compare(
        "Lead a bare triple vs a full house, both keeping the plan", best[TRIPLE], best[FULL_HOUSE], stage, lead
    )
    kinds = [(k, log.best(normal & (c["kind"] == k)), log.best(normal & (c["kind"] != k))) for k in (1, 2, 3, 4)]
    for name, seat, _ in SEATS:
        for kind, this, other in kinds:
            groups = values(d[f"left_{seat}"], range(1, 9), "{} left")
            log.compare(f"Lead a {KIND_NAMES[kind]}, by cards the {name} has", this, other, groups, lead, mix[:, kind])
    single = c["kind"] == SINGLE
    high = np.full(log.n, -1)
    low = np.full(log.n, 99)
    np.maximum.at(high, c["of"][single], c["key"][single])
    np.minimum.at(low, c["of"][single], c["key"][single])
    log.compare(
        "If you must lead a single: highest vs lowest",
        log.best(single & (c["key"] == high[c["of"]])),
        log.best(single & (c["key"] == low[c["of"]])),
        [(f"{name} has {n}", d[f"left_{seat}"] == n) for name, seat, _ in SEATS for n in (1, 2)],
        lead,
    )
    log.compare(
        "Break a bomb to lead", log.best(normal & (c["breaks"] > 0)), log.best(normal & (c["breaks"] == 0)), stage, lead
    )
    log.compare("Lead a bomb vs a normal play", log.best(c["bomb"]), log.best(normal), stage, lead)


def responses(log: Log) -> None:
    print("\n## Beating an opponent")
    d, c = log.d, log.c
    pas, beat, freq = log.best(c["kind"] == PASS), log.best(c["normal"]), log.share(c["normal"])
    enemy, change = d["enemy"] & (d["kind"] < BOMB), np.where(beat >= 0, c["change"][beat], 99)
    left, keys = bins(d["owner_left"], LEFT), bins(d["key"], KEYS)
    log.compare(
        "Beat vs pass, by change in plays left",
        beat,
        pas,
        [("one fewer", change == -1), ("same", change == 0), ("one more", change == 1), ("two more", change == 2)],
        enemy,
        freq,
    )
    for label, v in (("saves a play", -1), ("costs nothing", 0), ("adds a play", 1), ("adds two", 2)):
        log.compare(
            f"Beat vs pass when it {label}, by cards the opponent has", beat, pas, left, enemy & (change == v), freq
        )
    for kind in (SINGLE, PAIR, TRIPLE, FULL_HOUSE, 5, 6):
        log.compare(
            f"Beat a {KIND_NAMES[kind]} vs pass, by its rank", beat, pas, keys, enemy & (d["kind"] == kind), freq
        )
    for kind in (SINGLE, PAIR):
        mine = log.best((c["kind"] == kind) & (c["wilds"] == 0) & (c["key"] < 14))
        held = np.where(mine >= 0, c["held"][mine], 0)
        log.compare(
            f"Beat a {KIND_NAMES[kind]} using cards from a group of", mine, pas, values(held, range(kind, 5)), enemy
        )
    log.compare(
        "Beat vs pass, by who still acts",
        beat,
        pas,
        [
            ("last opponent played, partner still to act", (d["owner"] == 3) & (d["partner_kind"] != PASS)),
            ("last opponent played, partner passed earlier", (d["owner"] == 3) & (d["partner_kind"] == PASS)),
            ("next opponent played, partner has passed", (d["owner"] == 1) & (d["partner_kind"] == PASS)),
        ],
        enemy,
        freq,
    )
    for kind in (SINGLE, PAIR):
        mine = (c["kind"] == kind) & (d["kind"][c["of"]] == kind)
        low = np.full(log.n, 99)
        np.minimum.at(low, c["of"][mine], c["key"][mine])
        lowest = log.best(mine & (c["key"] == low[c["of"]]))
        for a, b, label in ((8, 11, "T-Q"), (11, 13, "K-A"), (13, 14, "level"), (14, 16, "a joker")):
            jump = log.best(mine & (c["key"] >= a) & (c["key"] < b) & (c["key"] > low[c["of"]]))
            log.compare(
                f"Beat a {KIND_NAMES[kind]} with {label} instead of the lowest that works",
                jump,
                lowest,
                left,
                d["enemy"],
            )


def partner(log: Log) -> None:
    print("\n## Partner")
    d, c = log.d, log.c
    pas, beat, freq = log.best(c["kind"] == PASS), log.best(c["normal"]), log.share(c["normal"])
    mate, change = (d["owner"] == PARTNER) & (d["kind"] < BOMB), np.where(beat >= 0, c["change"][beat], 99)
    keys = bins(d["key"], KEYS)
    for label, v in (("saves you a play", -1), ("costs nothing", 0), ("adds a play", 1)):
        log.compare(
            f"Overtake when it {label}, by the rank partner played", beat, pas, keys, mate & (change == v), freq
        )
    log.compare(
        "Overtake, by your cards left",
        beat,
        pas,
        [("1-2", d["left_me"] < 3), *bins(d["left_me"], ((3, "3-5"), *STAGE[1:]))],
        mate,
        freq,
    )
    bomb = log.best(c["bomb"])
    log.compare(
        "Bomb partner, by plays minus bombs left after",
        bomb,
        pas,
        values(np.where(bomb >= 0, c["net"][bomb], 99), range(-1, 5)),
        mate,
        log.share(c["bomb"]),
    )


def bombs(log: Log) -> None:
    print("\n## Bombs (when no normal play beats it)")
    d, c = log.d, log.c
    pas, normal, bomb = log.best(c["kind"] == PASS), log.best(c["normal"]), log.best(c["bomb"])
    freq, net = log.share(c["bomb"]), np.where(bomb >= 0, c["net"][bomb], 99)
    left, enemy = bins(d["owner_left"], LEFT), d["enemy"]
    stuck = enemy & (normal < 0) & (d["kind"] < BOMB)
    log.compare("By cards the opponent has", bomb, pas, left, stuck, freq)
    after = [("0 or fewer", net <= 0), *values(net, (1, 2, 3)), ("4+", (net >= 4) & (net < 99))]
    log.compare("By plays minus bombs left after it", bomb, pas, after, stuck, freq)
    for label, m in left:
        log.compare(f"Opponent has {label}, by plays minus bombs left after", bomb, pas, after, stuck & m, freq)
    log.compare("By what you bomb", bomb, pas, [(KIND_NAMES[k], d["kind"] == k) for k in range(1, BOMB)], stuck, freq)
    log.compare(
        "By position",
        bomb,
        pas,
        [
            ("last opponent played, partner yet to act", (d["owner"] == 3) & (d["partner_kind"] != PASS)),
            ("last opponent played, partner passed earlier", (d["owner"] == 3) & (d["partner_kind"] == PASS)),
            ("next opponent played, partner has passed", (d["owner"] == 1) & (d["partner_kind"] == PASS)),
        ],
        stuck,
        freq,
    )
    small = (
        (bomb >= 0)
        & (c["kind"][bomb] == BOMB)
        & (c["len"][bomb] == 4)
        & (c["key"][bomb] < 10)
        & (d["partner_kind"] == PASS)
    )
    log.compare("Four-card bomb of J or lower, partner passed", bomb, pas, left, stuck & small, freq)
    log.compare("Bomb although a normal play beats it", bomb, normal, left, enemy & (d["kind"] < BOMB), freq)
    log.compare("Over-bomb, by cards the opponent has", bomb, pas, left, enemy & (d["kind"] >= BOMB), freq)
    log.compare("Over-bomb, by plays minus bombs left after", bomb, pas, after, enemy & (d["kind"] >= BOMB), freq)
    strength = (
        np.where(c["kind"] == STRAIGHT_FLUSH, 60, np.where(c["len"] <= 5, c["len"] - 3, c["len"] - 2) * 20) + c["key"]
    )
    low = np.full(log.n, 9999)
    np.minimum.at(low, c["of"][c["bomb"]], strength[c["bomb"]])
    log.compare(
        "Use a bigger bomb than your smallest",
        log.best(c["bomb"] & (strength > low[c["of"]])),
        log.best(c["bomb"] & (strength == low[c["of"]])),
        left,
        enemy,
    )
    log.compare(
        "Bomb using a wild vs a natural bomb",
        log.best(c["bomb"] & (c["wilds"] > 0)),
        log.best(c["bomb"] & (c["wilds"] == 0)),
        left,
        enemy,
    )
    print("\n## Wilds")
    chosen = (c["chosen"] == 1) & (c["wilds"] > 0)
    used = np.bincount(c["kind"][chosen], c["wilds"][chosen], 11)
    print("\nWhere wilds go:", ", ".join(f"{KIND_NAMES[k]} {used[k] / used.sum():.0%}" for k in np.argsort(-used)[:8]))
    wild, plain = log.best(c["normal"] & (c["wilds"] > 0)), log.best(c["normal"] & (c["wilds"] == 0))
    change = np.where(wild >= 0, c["change"][wild], 99)
    only = enemy & (plain < 0)
    log.compare("Wild in a normal play to beat an opponent vs pass", wild, pas, bins(d["left_me"], STAGE), only)
    log.compare(
        "Same, by change in plays left",
        wild,
        pas,
        [("one fewer", change == -1), ("same", change == 0), ("one more", change == 1)],
        only,
    )


def signals(log: Log) -> None:
    """What other seats hold after an action everybody saw, next to all hands of the same size."""
    print("\n## Reading other players")
    d = log.d
    row, level = np.arange(log.n), d["level"].astype(np.int64)
    traits = {}
    for i, (_, seat, _) in enumerate(SEATS):
        hand = log.cards[:, i + 1]
        ranks = hand[:, :52].reshape(-1, 13, 4).sum(axis=2).astype(np.int16)
        wild = hand[row, level * 4 + 2]
        ranks[row, level] -= wild
        high = ranks[:, 10:].max(axis=1)
        traits[seat] = np.column_stack(
            [
                hand[:, 52:].any(axis=1),
                (ranks[row, level] + wild) > 0,
                (high >= 2) | (ranks[row, level] >= 2),
                (ranks >= 4).any(axis=1) | ((wild > 0) & (ranks == 3).any(axis=1)),
            ]
        ).astype(float)
    names = ("a joker", "a level card", "pair of Q+", "a bomb")
    size = {s: d[f"left_{s}"] for _, s, _ in SEATS}
    base = {
        s: np.stack([traits[s][size[s] == n].mean(axis=0) if (size[s] == n).any() else np.zeros(4) for n in range(28)])
        for s in size
    }
    # The last opponent acted just before us: on partner's play if partner still holds the trick. Our partner
    # acted before that: on the next opponent's play if that still holds.
    seen = {"prev": d["owner"] == PARTNER, "partner": d["owner"] == 1}
    print("\nChance of holding each, with the usual chance for that many cards in brackets\n")
    print("| Seen | " + " | ".join(names) + " | n |\n|---|---|---|---|---|---|")

    def show(label: str, seat: str, m: np.ndarray) -> None:
        m = m & (size[seat] > 0)
        if m.sum() >= 1000:
            now, usual = traits[seat][m].mean(axis=0), base[seat][size[seat][m]].mean(axis=0)
            print(
                f"| {label} |",
                " | ".join(f"{a:.0%} ({b:.0%})" for a, b in zip(now, usual, strict=True)),
                f"| {m.sum():,} |",
            )

    for who, seat in (("Opponent", "prev"), ("Partner", "partner")):
        for kind in (SINGLE, PAIR):
            for label, m in bins(d["key"], KEYS):
                show(
                    f"{who} passes on a {KIND_NAMES[kind]} {label}",
                    seat,
                    seen[seat] & (d[f"{seat}_kind"] == PASS) & (d["kind"] == kind) & m,
                )
    fresh = d["lead"]
    own = {"kind": d["chosen_kind"], "key": d["chosen_key"]}
    mine = np.column_stack(
        [
            log.keys[:, 14:].any(axis=1),
            (log.keys[:, 13] + d["wilds"]) > 0,
            (log.keys[:, 10:14] >= 2).any(axis=1),
            (log.keys[:, :14] >= 4).any(axis=1) | ((d["wilds"] > 0) & (log.keys[:, :14] == 3).any(axis=1)),
        ]
    ).astype(float)
    usual = np.stack(
        [mine[d["left_me"] == n].mean(axis=0) if (d["left_me"] == n).any() else np.zeros(4) for n in range(28)]
    )
    for kind in range(1, BOMB):
        for label, a, b in (("low (2-9)", 0, 8), ("high (T+)", 8, 16)):
            m = fresh & (own["kind"] == kind) & (own["key"] >= a) & (own["key"] < b)
            if m.sum() >= 1000:
                pairs = zip(mine[m].mean(axis=0), usual[d["left_me"][m]].mean(axis=0), strict=True)
                print(
                    f"| Leads a {label} {KIND_NAMES[kind]} |",
                    " | ".join(f"{x:.0%} ({y:.0%})" for x, y in pairs),
                    f"| {m.sum():,} |",
                )
    print(
        "\nAn opponent's hand by cards left\n\n| Cards | "
        + " | ".join(names)
        + " | all one rank |\n|---|---|---|---|---|---|"
    )
    hand = log.cards[:, 1]
    ranks = np.column_stack([hand[:, :52].reshape(-1, 13, 4).sum(axis=2), hand[:, 52:]])
    for n in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 27):
        m = size["next"] == n
        if not m.any():
            continue
        same = f"{(ranks[m].max(axis=1) == n).mean():.0%}" if n <= 5 else ""
        print(f"| {n} |", " | ".join(f"{v:.0%}" for v in traits["next"][m].mean(axis=0)), f"| {same} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batches", type=int, help="use only the first few batches")
    args = parser.parse_args()
    log = Log(args.folder, args.seed, args.batches)
    print(f"# {log.hands:,} hands, {log.n:,} decisions, {len(log.c['of']):,} playouts")
    for section in (hand_value, mixing, leads, responses, partner, bombs, signals):
        section(log)


if __name__ == "__main__":
    main()
