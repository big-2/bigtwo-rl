"""Strategy and creativity metrics computed from recorded games.

"Creative" here means **different from the obvious move and useful**, plus named plans a
human would recognise. Everything is measured from what happened at the table, so the same
yardstick applies to any agent. Rule-based and random players also hit some patterns by
luck; read a bot's numbers against theirs.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from bigtwo_rl.agents.rule_agent import TWO, Move, five_card_options, obvious_move
from bigtwo_rl.agents.search_agent import playout_after

from .arena import GameRecord, Turn

ENDGAME_CARDS = 7  # "towards the end": seven cards or fewer in hand
SAVED_COMBO_TURNS = 3  # own turns a combo must sit in hand, with a chance to spend it, to count as saved

PLAYS = {
    "two_into_combo": "Big 2, then combo to win",
    "control_finish": "Take control, then go out",
    "saved_combo": "Saved a five-card combo",
    "late_two": "Kept a 2 for the end",
    "baited_pass": "Passed, then won the trick back",
}


@dataclass
class SeatReport:
    """What one player did in one game."""

    won: bool
    cards_left: int
    plays: list[str] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)


def _own_five(hand: list[int]) -> bool:
    return bool(five_card_options(hand))


def _trick_won(turns: list[Turn], index: int) -> bool:
    """Everyone passed on the move at `index`, so the same player leads next."""
    seat = turns[index].seat
    following = turns[index + 1 : index + 4]
    return len(following) == 3 and all(t.seat != seat and not t.move for t in following)


def analyse_seat(game: GameRecord, seat: int) -> SeatReport:
    """Measure one seat of a game recorded with `record=True`."""
    turns = game.turns
    mine = [i for i, t in enumerate(turns) if t.seat == seat]
    report = SeatReport(won=game.winner == seat, cards_left=game.cards_left[seat])
    c = report.counts

    five_since: int | None = None  # own turns a five-card combo has been available but unplayed
    chose_to_save = False  # led or could have played, and kept the combo instead
    combo_saved = False
    two_combo_ready = False
    for n, i in enumerate(mine):
        turn = turns[i]
        hand, move = turn.hands[seat], turn.move
        c["decisions"] += turn.could_play and len(turn.view.legal) > 1

        # holding back
        if turn.last is not None and turn.could_play:
            c["could_beat"] += 1
            if not move:
                c["held_back"] += 1
                # it paid if their next play won the trick or went out
                nxt = next((j for j in mine[n + 1 :] if turns[j].move), None)
                if nxt is not None and (_trick_won(turns, nxt) or not set(turns[nxt].hands[seat]) - set(turns[nxt].move)):
                    c["held_back_paid"] += 1

        # big 2s: how deep into the hand are they spent?
        twos = sum(card >> 2 == TWO for card in move)
        if twos:
            c["twos_played"] += twos
            c["cards_when_two_played"] += twos * len(hand)
            c["twos_late"] += twos * (len(hand) <= ENDGAME_CARDS)

        # five-card combos: kept, played or broken
        has_five = _own_five(hand)
        if has_five:
            c["turns_with_combo"] += 1
            if five_since is None:
                five_since = n
                chose_to_save = False
                c["combos_held"] += 1
            if len(move) == 5:
                c["combos_played"] += 1
                if chose_to_save and n - five_since >= SAVED_COMBO_TURNS:
                    c["combos_saved"] += 1
                    combo_saved = True
                five_since = None
            elif move and not _own_five([x for x in hand if x not in move]):
                c["combos_broken"] += 1
                five_since = None
            elif turn.last is None or (turn.could_play and not move):
                chose_to_save = True
        else:
            five_since = None

        # the textbook ending: a 2 plus a five-card combo and nothing else
        if len(hand) in (6, 7) and not two_combo_ready:
            rest = [x for x in hand if x >> 2 != TWO]
            if len(rest) == 5 and _own_five(rest):
                two_combo_ready = True
                c["two_combo_ready"] += 1

        if turn.last is None:
            c["leads"] += 1
            c["lead_cards"] += len(move)

    if report.won:
        _name_winning_plays(report, turns, mine, seat, combo_saved)
    return report


def _name_winning_plays(report: SeatReport, turns: list[Turn], mine: list[int], seat: int, combo_saved: bool) -> None:
    c = report.counts
    played = [i for i in mine if turns[i].move]
    final = turns[played[-1]].move
    c["final_cards"] += len(final)

    if len(played) >= 2 and turns[played[-1]].last is None:
        setup = turns[played[-2]]
        # they had to *take* control (beat someone), then go out in one move
        if setup.last is not None and len(final) >= 2 and _trick_won(turns, played[-2]):
            report.plays.append("control_finish")
            if setup.move[-1] >> 2 == TWO and len(final) == 5:
                report.plays.append("two_into_combo")
    if combo_saved:
        report.plays.append("saved_combo")
    if any(turns[i].move and turns[i].move[-1] >> 2 == TWO and len(turns[i].hands[seat]) <= ENDGAME_CARDS for i in mine):
        report.plays.append("late_two")
    for n, i in enumerate(mine):
        # deliberately let a trick go in the endgame, then won the very next trick contested
        if turns[i].last is not None and turns[i].could_play and not turns[i].move and len(turns[i].hands[seat]) <= ENDGAME_CARDS:
            nxt = next((j for j in mine[n + 1 :] if turns[j].move), None)
            if nxt is not None and turns[nxt].last is not None and (nxt == played[-1] or _trick_won(turns, nxt)):
                report.plays.append("baited_pass")
                break
    if c["two_combo_ready"]:
        c["two_combo_won"] += 1
    c["creative_wins"] += bool(set(report.plays) & {"control_finish", "two_into_combo", "saved_combo", "baited_pass"})
    for name in report.plays:
        c[f"play_{name}"] += 1


def surprise_payoff(game: GameRecord, seat: int) -> Counter:
    """How often a seat left the obvious path, and whether that helped.

    For each surprising move, both it and the obvious move are played out from the *true*
    deal with rule play. The agent never saw that deal, so a positive average gain cannot
    come from peeking. The continuation is the rule player, not the agent itself.
    """
    c: Counter = Counter()
    for t in game.turns:
        if t.seat != seat or len(t.view.legal) < 2:
            continue
        c["choices"] += 1
        obvious = obvious_move(t.view)
        # same ranks in a different suit is not a different idea
        if [x >> 2 for x in obvious] == [x >> 2 for x in t.move]:
            continue
        c["surprises"] += 1
        hands = [t.hands[(seat + k) % 4] for k in range(4)]
        ours = playout_after(hands, t.move, t.last, t.passes)[0] == 0
        theirs = playout_after(hands, obvious, t.last, t.passes)[0] == 0
        c["surprise_gain"] += ours - theirs
        c["surprise_won"] += ours and not theirs
        c["surprise_lost"] += theirs and not ours
    return c


def summarise(games: Iterable[tuple[GameRecord, int]]) -> dict[str, Any]:
    """Aggregate (game, seat) pairs into the metrics shown on the dashboard."""
    total: Counter = Counter()
    n = wins = left = 0
    for game, seat in games:
        report = analyse_seat(game, seat)
        total.update(report.counts)  # not `+=`, which drops negative totals
        total.update(surprise_payoff(game, seat))
        n += 1
        wins += report.won
        left += report.cards_left

    def per(a: str, b: str) -> float | None:
        return round(total[a] / total[b], 4) if total[b] else None

    def of_wins(key: str) -> float | None:
        return round(total[key] / wins, 4) if wins else None

    return {
        "games": n,
        "win_rate": round(wins / n, 4),
        "cards_left": round(left / n, 2),
        "creative_win_share": of_wins("creative_wins"),
        "plays": {name: of_wins(f"play_{name}") for name in PLAYS},
        "play_counts": {name: total[f"play_{name}"] for name in PLAYS},
        "hold_back_rate": per("held_back", "could_beat"),
        "hold_back_paid": per("held_back_paid", "held_back"),
        "surprise_rate": per("surprises", "choices"),
        "surprise_gain": per("surprise_gain", "surprises"),
        "surprises": total["surprises"],
        "twos_late": per("twos_late", "twos_played"),
        "cards_when_two_played": per("cards_when_two_played", "twos_played"),
        "combo_kept": per("combos_played", "combos_held"),
        "combo_broken": per("combos_broken", "combos_held"),
        "combo_saved": per("combos_saved", "combos_played"),
        "two_combo_ready": round(total["two_combo_ready"] / n, 4),
        "two_combo_ready_count": total["two_combo_ready"],
        "two_combo_won": per("two_combo_won", "two_combo_ready"),
        "final_cards": round(total["final_cards"] / wins, 2) if wins else None,
        "lead_size": per("lead_cards", "leads"),
    }
