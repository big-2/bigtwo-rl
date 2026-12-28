"""The endgame solver's certificates, checked by a separate brute-force calculation on the Python rules."""

import copy
from collections import Counter, defaultdict
from itertools import permutations

import numpy as np
import pytest
import torch

engine = pytest.importorskip("guandan_engine")

from guandan_rl.agents.fast import FastQNetwork  # noqa: E402
from guandan_rl.core.features import encode_actions, encode_state  # noqa: E402
from guandan_rl.core.game import GuandanHand  # noqa: E402
from guandan_rl.core.match import Score  # noqa: E402
from guandan_rl.training.search_trainer import to_engine  # noqa: E402

NONE = np.zeros((4, 54), dtype=np.uint8)
LEVEL = 0


def small_spot(rng, sizes):
    """Cards of distinct (rank, suit) types where each rank has one suit, so suits carry no information."""
    pool = np.repeat(rng.choice(np.r_[np.arange(1, 13) * 4, 52, 53, 2], 4, replace=False), 2)
    cards = rng.permutation(pool)[: sum(sizes)]
    ends = np.cumsum((0, *sizes))
    hands = np.stack([np.bincount(cards[a:b], minlength=54) for a, b in zip(ends[:-1], ends[1:], strict=True)])
    return hands.astype(np.uint8), cards


def all_deals(cards, sizes):
    """Every distinct deal with its probability, from all orderings of the cards."""
    ends, deals = np.cumsum((0, *sizes)), defaultdict(int)
    for order in permutations(cards.tolist()):
        deals[tuple(tuple(sorted(order[a:b])) for a, b in zip(ends[:-1], ends[1:], strict=True))] += 1
    total = sum(deals.values())
    for deal, n in deals.items():
        yield GuandanHand(np.stack([np.bincount(h, minlength=54) for h in deal]), LEVEL, 0, NONE), n / total


def result(game):
    team, levels = game.result()
    return levels if team == 0 else -levels


def brute_force(worlds, policy, replying):
    """Team 0's value when `replying` players answer `policy` as well as possible, sharing their cards."""
    done = sum(w * result(g) for g, w in worlds if g.done)
    worlds = [(g, w) for g, w in worlds if not g.done]
    if not worlds:
        return done
    # Everyone has seen the same moves so far, so the same player acts in every world.
    player = worlds[0][0].current_player
    assert all(g.current_player == player for g, _ in worlds)
    after = defaultdict(list)
    if player not in replying:
        for g, w in worlds:
            move = policy(g)
            h = copy.deepcopy(g)
            h.step(move)
            after[move].append((h, w))
        return done + sum(brute_force(x, policy, replying) for x in after.values())
    groups = defaultdict(list)
    for g, w in worlds:
        groups[tuple(g.hands[p].tobytes() for p in replying)].append((g, w))
    # The replying players know which group they are in, and nobody else reacts to it before a card is played.
    best = max if player % 2 == 0 else min
    for group in groups.values():
        options = []
        for move in group[0][0].legal_moves():
            stepped = [(copy.deepcopy(g), w) for g, w in group]
            for g, _ in stepped:
                g.step(move)
            options.append(brute_force(stepped, policy, replying))
        done += best(options)
    return done


@pytest.mark.parametrize("seed", range(6))
def test_certificates_match_brute_force(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = FastQNetwork(16, 8, 8)
    sizes = [(2, 1, 1, 2), (1, 2, 2, 1), (2, 2, 1, 1)][seed % 3]
    hands, cards = small_spot(rng, sizes)
    game = engine.Endgame(engine.Hand(hands, LEVEL, 0, NONE, 0))
    value, gains, floor, ceiling = game.check(to_engine(net))

    @torch.no_grad()
    def policy(g):
        moves = g.legal_moves()
        states = torch.from_numpy(encode_state(g, Score((LEVEL, LEVEL), 0))[None])
        q = net(states, torch.from_numpy(encode_actions(g, moves)), torch.zeros(len(moves), dtype=torch.long))
        return moves[int(q.argmax())]

    worlds = list(all_deals(cards, sizes))
    assert game.size[0] == len(worlds)
    assert brute_force(worlds, policy, ()) == pytest.approx(value, abs=1e-6)
    for p in range(4):
        gain = (brute_force(worlds, policy, (p,)) - value) * (1 if p % 2 == 0 else -1)
        assert gain == pytest.approx(gains[p], abs=1e-6)
    assert brute_force(worlds, policy, (1, 3)) == pytest.approx(floor, abs=1e-6)
    assert brute_force(worlds, policy, (0, 2)) == pytest.approx(ceiling, abs=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_solution_is_an_equilibrium(seed):
    rng = np.random.default_rng(100 + seed)
    hands, _ = small_spot(rng, (2, 2, 2, 2))
    game = engine.Endgame(engine.Hand(hands, LEVEL, 0, NONE, 0))
    value, gains, floor, ceiling = game.solve(3000, 0.003)
    assert max(gains) <= 0.003 and min(gains) >= -1e-9
    assert floor - 1e-9 <= value <= ceiling + 1e-9
    spots = game.advice()
    assert sum(chance for chance, _, _ in spots) == pytest.approx(1)
    assert all(sum(m[3] for m in moves) == pytest.approx(1) for _, _, moves in spots)


def test_two_player_endings_match_minimax():
    """With one player left on each side nothing is hidden, so plain minimax gives the answer."""
    def minimax(game):
        if game.done:
            return result(game)
        values = []
        for move in game.legal_moves():
            after = copy.deepcopy(game)
            after.step(move)
            values.append(minimax(after))
        return max(values) if game.current_player % 2 == 0 else min(values)

    rng, checked = np.random.default_rng(1), 0
    while checked < 12:
        hands, _ = small_spot(rng, (1, 1, 3, 3))
        slow, fast = GuandanHand(hands, LEVEL, 0, NONE), engine.Hand(hands, LEVEL, 0, NONE, 0)
        while not slow.done and len(slow.finish_order) < 2:
            pick = int(rng.integers(len(slow.legal_moves())))
            slow.step(slow.legal_moves()[pick])
            fast.step(pick)
        if slow.done:
            continue
        # The solver averages over who holds what, so do the same: both sides know which case they are in.
        a, b = (p for p in range(4) if slow.cards_left[p])
        pool = np.repeat(np.arange(54), slow.hands.sum(axis=0).astype(int))
        orders = Counter(tuple(sorted(o[: slow.cards_left[a]])) for o in permutations(pool.tolist()))
        expected = 0.0
        for held, n in orders.items():
            case = copy.deepcopy(slow)
            case.hands[a] = np.bincount(held, minlength=54)
            case.hands[b] = np.bincount(pool, minlength=54) - case.hands[a]
            expected += minimax(case) * n / orders.total()
        value, gains, floor, ceiling = engine.Endgame(fast).solve(1000, 1e-4)
        assert value == pytest.approx(expected, abs=1e-3)
        # Single best replies are team best replies here, so the bounds close too.
        assert ceiling - floor == pytest.approx(gains[a] + gains[b], abs=1e-9)
        checked += 1


def test_straight_flush_spots_are_refused():
    hands = NONE.copy()
    hands[0, [4, 8, 12, 16, 20]] = 1  # 3-7 of one suit
    hands[1, 41], hands[2, 41], hands[3, 45] = 1, 1, 1
    with pytest.raises(ValueError):
        engine.Endgame(engine.Hand(hands, LEVEL, 0, NONE, 0))
    hands[0, 20], hands[0, 21] = 0, 1
    assert engine.Endgame(engine.Hand(hands, LEVEL, 0, NONE, 0)).size[0] > 1


def test_endgames_from_self_play_are_certified():
    torch.manual_seed(0)
    net = to_engine(FastQNetwork(16, 8, 8))
    data = engine.solve_endgames(net, 40, 1, threads=2, max_total=8, max_nodes=5000, others=[net])
    proofs, rows = data["proofs"], data["rows"]
    assert len(proofs) > 5 and proofs.shape[1] == 4  # equilibrium, the same without mixing, two networks
    assert (proofs[:, 2] == proofs[:, 3]).all()
    assert (proofs[:, :, 1:5] > -1e-9).all()
    assert proofs[:, 0, 1:5].max() <= proofs[:, 2, 1:5].max()
    first = rows[rows[:, 0] == 0]
    assert len(rows) == len(data["own"])
    for column in (6, 8, 9):  # shares of the equilibrium and both networks add up to one per hand
        for hand in np.unique(first[:, 1]):
            assert first[first[:, 1] == hand, column].sum() == pytest.approx(1)


def test_beliefs_are_calibrated():
    """Exact beliefs give the real deal as much probability, on average, as they claim to."""
    torch.manual_seed(1)
    net = FastQNetwork(16, 8, 8)
    with torch.no_grad():
        net.head[-1].weight *= 20  # opinionated enough for plays to say something about hands
    options = {"threads": 2, "max_total": 8, "max_nodes": 5000, "rounds": 1}
    given, claimed = engine.solve_endgames(to_engine(net), 600, 3, **options)["calibration"].T
    blind = engine.solve_endgames(to_engine(net), 600, 3, beliefs=False, **options)["calibration"][:, 0]
    error = (given - claimed).std() / np.sqrt(len(given))
    assert abs((given - claimed).mean()) < 4 * error
    assert given.mean() > blind.mean() + 0.1
