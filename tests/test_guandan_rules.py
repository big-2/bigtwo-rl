"""Rules tests for the Guandan engine."""

from itertools import combinations

import numpy as np
import pytest

from guandan_rl.core import PASS_MOVE, GuandanHand, GuandanMatch, Score, advance, beats, interpret, legal_moves
from guandan_rl.core import moves as mv
from guandan_rl.core.cards import ACE, RANKS, counts_from_cards, deal, parse_card
from guandan_rl.core.match import exchange_tribute

R = RANKS.index


def cards(text):
    return [parse_card(c) for c in text.split()]


def kinds(text, level="2"):
    return {(m.kind, m.key) for m in interpret(cards(text), R(level))}


def hand(*texts, level="2", leader=0):
    return GuandanHand(np.stack([counts_from_cards(cards(t)) for t in texts]), R(level), leader)


def play(game, text):
    move = interpret(cards(text), game.level)[0] if text else PASS_MOVE
    game.step(move)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("BJ", {(mv.SINGLE, 15)}),
        ("2H", {(mv.SINGLE, 13)}),
        ("SJ SJ", {(mv.PAIR, 14)}),
        ("SJ BJ", set()),
        ("SJ 2H", set()),  # wild cannot be a joker
        ("KD 2H", {(mv.PAIR, R("K"))}),
        ("AD 2C 3C 4C 5S", {(mv.STRAIGHT, R("5"))}),
        ("TD JC QC KC AS", {(mv.STRAIGHT, ACE)}),
        ("JD QC KC AC 2S", set()),  # no wrap-around
        ("AD AC 2D 2C 3S 3S", {(mv.TUBE, R("3"))}),
        ("QD QC KD KC AS AS", {(mv.TUBE, ACE)}),
        ("AD AC AS 2D 2C 2S", {(mv.PLATE, R("2"))}),
        ("3D 3C 3S 4D 4C 5S", set()),
        ("3D 4D 5D 6D 7D", {(mv.STRAIGHT_FLUSH, R("7"))}),
        ("4D 5D 6D 7D 2H", {(mv.STRAIGHT_FLUSH, R("7")), (mv.STRAIGHT_FLUSH, R("8"))}),
        ("AD AC KD KC 2H", {(mv.FULL_HOUSE, ACE), (mv.FULL_HOUSE, R("K"))}),
        ("7D 7C 7S BJ BJ", {(mv.FULL_HOUSE, R("7"))}),
        ("7D 7C BJ BJ 2H", {(mv.FULL_HOUSE, R("7"))}),
        ("SJ SJ BJ BJ", {(mv.JOKER_BOMB, 0)}),
        ("9D 9C 9S 2H 2H", {(mv.BOMB, R("9")), (mv.FULL_HOUSE, R("9"))}),
    ],
)
def test_interpret(text, expected):
    assert kinds(text) == expected


def test_bomb_order():
    ladder = [
        "3D 3C 3S 4D 4C", "3D 3C 3S 3H", "AD AC AS AH", "3D 3C 3S 3H 3D", "3D 4D 5D 6D 7D", "4D 5D 6D 7D 8D",
        "3D 3C 3S 3H 3D 3C", "3D 3C 3S 3H 3D 3C 3S", "SJ SJ BJ BJ",
    ]
    ladder = [interpret(cards(t), R("2"))[0] for t in ladder]
    for i, a in enumerate(ladder):
        for j, b in enumerate(ladder):
            assert beats(a, b) == (i > j)


def test_level_card_outranks_ace_but_is_natural_in_sequences():
    five, ace = interpret(cards("5D"), R("5"))[0], interpret(cards("AD"), R("5"))[0]
    assert beats(five, ace)
    assert kinds("3D 4C 5C 6C 7S", level="5") == {(mv.STRAIGHT, R("7"))}


def test_generator_matches_exhaustive_enumeration():
    """Canonical generation must offer every (kind, key, size) that any subset can form."""
    rng = np.random.default_rng(0)
    for trial in range(60):
        level = int(rng.integers(13))
        pool = [level * 4 + 2] * 2 + [c for r in rng.choice(13, 5, replace=False) for c in range(r * 4, r * 4 + 4)]
        if trial % 3 == 0:
            pool += [52, 52, 53, 53]
        if trial % 3 == 1:  # straight/flush-heavy hands
            start = int(rng.integers(8))
            pool = [level * 4 + 2] * 2 + [r * 4 + s for r in range(start, start + 6) for s in (0, 1)] * 2
        held = [int(c) for c in rng.choice(pool, 10, replace=False)]
        if max(held.count(c) for c in held) > 2:
            continue
        expected = {
            (m.kind, m.key, n)
            for n in range(1, 11)
            for sub in set(combinations(sorted(held), n))
            for m in interpret(sub, level)
        }
        generated = legal_moves(counts_from_cards(held), level)
        assert {(m.kind, m.key, len(m.cards)) for m in generated} == expected
        assert len(set(generated)) == len(generated)


def test_followups_equal_filtered_leads():
    rng = np.random.default_rng(1)
    for _ in range(40):
        level, hands = int(rng.integers(13)), deal(rng)
        leads = legal_moves(hands[0], level)
        for m in leads:
            assert any(x[:2] == m[:2] for x in interpret(m.cards, level))
            assert (counts_from_cards(m.cards) <= hands[0]).all()
        others = legal_moves(hands[1], level)
        for prev in others[:: max(1, len(others) // 15)]:
            follow = legal_moves(hands[0], level, prev)
            assert set(follow) == {m for m in leads if beats(m, prev)} | {PASS_MOVE}


def test_cannot_pass_on_lead_and_must_beat():
    g = hand("3D 9D", "4D 5D", "6D 7D", "8D TD")
    assert not g.is_legal(PASS_MOVE)
    play(g, "9D")
    with pytest.raises(ValueError, match="Illegal"):
        play(g, "4D")


def test_partner_takes_lead_when_winner_has_gone_out():
    g = hand("AD", "4D 5D", "6D 7D", "8D TD")
    play(g, "AD")
    for _ in range(3):
        play(g, "")
    assert g.current_player == 2
    assert g.last_move is None


def test_trick_continues_after_player_goes_out():
    g = hand("9D", "TD 5D", "6D 7D", "8D 3D")
    play(g, "9D")
    play(g, "TD")
    play(g, "")
    play(g, "")
    assert g.current_player == 1
    assert g.last_move is None


@pytest.mark.parametrize(
    ("order", "result"),
    [([0, 2, 1, 3], (0, 3)), ([1, 0, 3, 2], (1, 2)), ([0, 1, 3, 2], (0, 1))],
)
def test_result(order, result):
    g = hand("3D", "3D", "3D", "3D")
    g.finish_order, g.done = order, True
    assert g.result() == result


def test_double_down_ends_hand_immediately():
    g = hand("AD", "4D 5D", "KD", "8D TD")
    play(g, "AD")
    for _ in range(3):
        play(g, "")
    play(g, "KD")
    assert g.done
    assert g.result() == (0, 3)


def test_scoring_and_passing_ace():
    s, w = advance(Score((R("Q"), 0), 0), 0, 3)
    assert (s.levels[0], w) == (ACE, None)  # cannot skip A
    assert advance(s, 0, 2)[1] == 0
    s1, w = advance(s, 0, 1)
    assert (w, s1.levels[0], s1.ace_failures) == (None, ACE, (1, 0))
    s2, w = advance(s1, 1, 2)
    assert (w, s2.levels, s2.declarer) == (None, (ACE, 2), 1)
    # A team at A that wins while the opponents declare must still play A.
    s3, w = advance(s2, 0, 3)
    assert (w, s3.levels, s3.declarer) == (None, (ACE, 2), 0)
    s4, _ = advance(s3, 1, 1)
    assert s4.levels == (0, 3)
    assert s4.ace_failures == (0, 0)


def test_single_tribute():
    h = np.stack([counts_from_cards(cards(t)) for t in ("3D KD", "4D 5D", "6D 7D", "2H AD 9D")])
    leader, (t,) = exchange_tribute(h, [0, 1, 2, 3], R("2"))
    assert (leader, t.card, t.returned) == (3, parse_card("AD"), parse_card("3D"))  # wild 2H is exempt
    assert h[0, parse_card("AD")] == 1
    assert h[3, parse_card("3D")] == 1


def test_double_tribute_goes_by_card_strength():
    h = np.stack([counts_from_cards(cards(t)) for t in ("3D", "BJ 5D", "4D", "AD 9D")])
    leader, ts = exchange_tribute(h, [2, 0, 3, 1], R("2"))
    assert leader == 1
    assert [(t.giver, t.receiver) for t in ts] == [(1, 2), (3, 0)]


def test_double_tribute_tie_goes_to_player_after_first():
    h = np.stack([counts_from_cards(cards(t)) for t in ("3D", "AC 5D", "4D", "AD 9D")])
    leader, ts = exchange_tribute(h, [2, 0, 1, 3], R("2"))
    assert leader == 3
    assert [(t.giver, t.receiver) for t in ts] == [(3, 2), (1, 0)]


def test_anti_tribute():
    split = np.stack([counts_from_cards(cards(t)) for t in ("3D", "BJ", "4D", "BJ")])
    assert exchange_tribute(split.copy(), [0, 2, 1, 3], 0) == (0, [])
    # In a single tribute only the last player's own jokers count.
    assert exchange_tribute(split.copy(), [0, 1, 2, 3], 0)[1] != []


def test_random_matches_conserve_cards_and_terminate():
    rng = np.random.default_rng(2)
    for _ in range(3):
        match = GuandanMatch(rng)
        for _ in range(500):
            g = match.start_hand()
            assert g.cards_left == [27] * 4
            while not g.done:
                legal = g.legal_moves()
                g.step(legal[rng.integers(len(legal))])
                assert ((g.hands + g.played).sum(axis=0) == 2).all()
                assert (g.known <= g.hands).all()
            assert sorted(g.finish_order) == [0, 1, 2, 3]
            match.finish_hand()
            if match.winner is not None:
                break
        assert match.winner is not None
