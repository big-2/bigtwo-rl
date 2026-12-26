"""Creativity metrics on hand-built games."""

import pytest

from bigtwo_rl.agents import PlayerView, RuleAgent
from bigtwo_rl.core.cards import string_to_card
from bigtwo_rl.evaluation import GameRecord, Turn, analyse_seat, play_game, summarise


def cards(text: str) -> tuple[int, ...]:
    return tuple(sorted(string_to_card(c) for c in text.split()))


def script(hands: list[str], moves: list[str], could: list[bool] | None = None) -> GameRecord:
    """Seat 0 moves first; '' is a pass."""
    state = [list(cards(h)) for h in hands]
    turns, last, passes = [], None, 0
    for i, text in enumerate(moves):
        seat, move = i % 4, cards(text) if text else ()
        can = could[i] if could else bool(move)
        legal = {move: 1, **({(99,): 2} if can else {})}
        view = PlayerView(hand=list(state[seat]), last=last, counts=[len(state[(seat + k) % 4]) for k in range(4)], legal=legal)
        turns.append(Turn(seat, move, last, passes, [list(h) for h in state], can, view))
        state[seat] = [c for c in state[seat] if c not in move]
        if move:
            last, passes = move, 0
        else:
            passes += 1
            if passes == 3:
                last, passes = None, 0
    left = [len(h) for h in state]
    return GameRecord(0, left.index(0), left, turns)


def test_two_then_straight_is_recognised():
    game = script(
        ["3D 4D 5C 6H 7S 8D 2S", "9D 9C 9H", "TD TC TH", "JD JC JH"],
        ["3D", "9D", "TD", "JD", "2S", "", "", "", "4D 5C 6H 7S 8D"],
    )
    report = analyse_seat(game, 0)
    assert report.won
    assert {"two_into_combo", "control_finish", "late_two"} <= set(report.plays)
    assert report.counts["two_combo_ready"] == 1
    assert report.counts["two_combo_won"] == 1
    assert report.counts["creative_wins"] == 1


def test_leading_twice_is_not_a_control_finish():
    # never had to win a trick from anyone, so no plan to credit
    game = script(["3D 9S 9H", "4D 4C", "5D 5C", "6D 6C"], ["3D", "", "", "", "9S 9H"])
    assert analyse_seat(game, 0).plays == []


def test_breaking_a_straight_is_counted():
    game = script(["3D 4D 5C 6H 7S", "TD TC", "JD", "KD KC"], ["5C", "TD", "JD"])
    counts = analyse_seat(game, 0).counts
    assert counts["combos_held"] == 1
    assert counts["combos_broken"] == 1
    assert counts["combos_saved"] == 0


def test_saved_combo_needs_a_choice_not_just_waiting():
    hands = ["3D 9H 9S 4D 5C 6H 7S 8D", "TD TC TH TS", "JD JC JH JS", "KD KC KH KS"]
    # leads a 3 and then a pair of 9s while holding the straight, and finishes with it
    moves = ["3D", "", "", "", "9H 9S", "", "", ""]
    saved = script(hands, [*moves, "4D 5C 6H 7S 8D"])
    assert analyse_seat(saved, 0).counts["combos_saved"] == 0  # only two turns
    hands[0] = "3D 3C 9H 9S 4D 5C 6H 7S 8D"
    saved = script(hands, ["3D", "", "", "", "3C", "", "", "", "9H 9S", "", "", "", "4D 5C 6H 7S 8D"])
    assert "saved_combo" in analyse_seat(saved, 0).plays
    # same wait, but only because they never had a playable move
    hands = ["4D 5C 6H 7S 8D", "TD TC TH TS JH", "JD JC QH QS", "KD KC KH KS"]
    turns = script(hands, ["", "TD", "JD", "KD", "", "TC", "JC", "KC", "", "TH", "QH", "KH", "", "JH", "QS", "KS"])
    assert analyse_seat(turns, 0).counts["combos_saved"] == 0


def test_held_back_counts_only_real_choices():
    game = script(["3D AS", "4D 2D", "5D", "6D 6C"], ["3D", "", "5D"], could=[True, True, True])
    assert analyse_seat(game, 1).counts["held_back"] == 1
    game = script(["3D AS", "4D 2D", "5D", "6D 6C"], ["3D", "", "5D"], could=[True, False, True])
    assert analyse_seat(game, 1).counts["held_back"] == 0


def test_rule_player_never_surprises_itself():
    games = [(play_game([RuleAgent()] * 4, s, record=True), s % 4) for s in range(20)]
    stats = summarise(games)
    assert stats["surprise_rate"] == 0
    assert stats["hold_back_rate"] is not None
    assert stats["games"] == 20


@pytest.mark.parametrize("seat", range(4))
def test_exactly_one_winner(seat):
    game = play_game([RuleAgent()] * 4, 5, record=True)
    assert analyse_seat(game, seat).won == (game.winner == seat)
