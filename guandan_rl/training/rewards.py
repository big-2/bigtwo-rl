"""Team rewards. Both partners always receive the same return, and teams sum to zero."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import lru_cache

from ..core.cards import ACE
from ..core.match import Score, advance

# Assumed chance of winning by 1, 2 or 3 levels, given that a team wins the hand.
DEFAULT_GAIN_PROBS = (0.3, 0.35, 0.35)


class TeamReward(ABC):
    """Maps a hand result to the winning team's reward; the losers get the negative."""

    @abstractmethod
    def team_rewards(self, score: Score, winner: int, gain: int) -> tuple[float, float]:
        """Return (team 0 reward, team 1 reward) for a hand played at ``score``."""


class LevelReward(TeamReward):
    """Levels gained, scaled to +-1. Playing for partner matters: 1st+2nd is worth 3x 1st+4th."""

    def team_rewards(self, score: Score, winner: int, gain: int) -> tuple[float, float]:
        value = gain / 3
        return (value, -value) if winner == 0 else (-value, value)


@lru_cache(maxsize=4)
def match_equity(
    gain_probs: tuple[float, ...] = DEFAULT_GAIN_PROBS, ace_failure_limit: int | None = 3, tolerance: float = 1e-6
) -> dict[Score, float]:
    """Team 0's match-win probability from every score, assuming evenly matched teams."""
    failures = [(a, b) for a in range(3) for b in range(3)]
    scores = [
        Score((a, b), d, f)
        for a in range(13)
        for b in range(13)
        for d in range(2)
        for f in failures
        if (f[0] == 0 or a == ACE) and (f[1] == 0 or b == ACE)
    ]
    transitions = {
        s: [
            (0.5 * p, *advance(s, winner, gain, ace_failure_limit))
            for winner in range(2)
            for gain, p in enumerate(gain_probs, start=1)
        ]
        for s in scores
    }
    equity = dict.fromkeys(scores, 0.5)
    change = 1.0
    while change > tolerance:
        change = 0.0
        for s in reversed(scores):
            value = sum(p * (equity[nxt] if won is None else float(won == 0)) for p, nxt, won in transitions[s])
            change = max(change, abs(value - equity[s]))
            equity[s] = value
    return equity


class MatchEquityReward(TeamReward):
    """Change in match-win probability.

    Unlike :class:`LevelReward` this knows, for example, that 1st+4th is a failure
    when declaring at A, and that stopping the opponents there is worth a lot.
    """

    def __init__(
        self,
        scale: float = 3.0,
        gain_probs: Sequence[float] = DEFAULT_GAIN_PROBS,
        ace_failure_limit: int | None = 3,
    ):
        self.scale = scale
        self.ace_failure_limit = ace_failure_limit
        self.equity = match_equity(tuple(gain_probs), ace_failure_limit)

    def team_rewards(self, score: Score, winner: int, gain: int) -> tuple[float, float]:
        after, won = advance(score, winner, gain, self.ace_failure_limit)
        value = (self.equity[after] if won is None else float(won == 0)) - self.equity[score]
        return self.scale * value, -self.scale * value


REWARDS = {"levels": LevelReward, "equity": MatchEquityReward}
