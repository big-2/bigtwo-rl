# Guandan strategy: what self-play shows

From the `guandan_v4` agent playing all four seats: 64,000 hands (32,000 general, 32,000 focused).
Goal: win the single hand. Tribute is not simulated here.

**How to read the numbers.** "What-if" effects replay the same deal twice, once per option, with the
agent finishing both. Effects are given as levels per hand (a hand is worth ±1 to ±3) and change in the
chance that your team wins. Standard errors are 0.01-0.08 levels unless noted.

## What a card is worth
Effect of your team holding one more, from a regression on the deal:

| Card | Levels | Win chance |
|---|---|---|
| Wild (heart of the level) | +0.58 | +10.8 pts |
| Natural bomb | +0.54 | +10.5 pts |
| Big joker | +0.35 | +5.6 pts |
| Opening lead | +0.29 | +5.4 pts |
| Small joker | +0.14 | +1.4 pts |
| Other level card | +0.11 | +1.9 pts |
| Ace | +0.05 | +1.0 pts |

These holdings explain only about 27% of the variation in results.

## Leading
What the agent leads, by cards left in its hand:

| Cards left | Most common leads |
|---|---|
| 21-27 | straight 32%, single 22%, full house 18%, tube 17% |
| 11-20 | single 35%, full house 24%, pair 16%, straight 10%, tube 8% |
| 6-10 | single 45%, pair 26%, full house 18%, bare triple 8% |
| 1-5 | single 57%, pair 28%, bare triple 7% |

- **Lead long combinations early, small ones later.** With both available, the agent leads a 5-6 card
  combination 73% of the time at 21+ cards, 49% at 11-20 and 32% at 6-10. The average gain from going
  long is about zero early (+0.04) and -0.38 at 6-10 cards.
- **Lead low.** Median lead is a 7 for singles and pairs and a full house of 6s. Low singles beat K+ singles by
  about 0.1 levels at 11-20 cards.
- **Attach a pair to your triples.** A bare triple costs 0.33-0.67 levels against the best other lead.
- **Plates (two consecutive triples) are rarely right**: 0.7-0.8 levels worse than the best other lead.
- **Do not lead bombs**: -0.5 to -0.9 levels with 6+ cards.

## Bombs
- **Keep them whole.** Breaking one to lead costs 0.8-1.4 levels (15-23 pts) with 6+ cards. Breaking
  one to beat an opponent costs about 0.5 levels (9 pts) against passing.
- **Do not bomb what a normal play can beat**: -0.3 to -0.4 levels.
- **When only a bomb beats it, look at the opponent's card count**:

| Cards the opponent has | Bomb vs pass | Win chance |
|---|---|---|
| 11+ | -0.11 | -2.4 pts |
| 6-10 | -0.05 | 0.0 pts |
| 3-5 | +0.09 | +2.6 pts |
| 1-2 | **+0.50** | **+14.2 pts** |

- **Bomb when it lets you finish**: +0.16 levels (+4.7 pts) if at most one normal play remains
  afterwards. With two or more turns left it averages slightly negative.
- **Over-bombing follows the same rule**: +0.40 against an opponent with 1-5 cards, -0.16 to -0.24
  against one with 11 or more.
- **Saving is not hoarding.** About 6.3 bombs are played per hand, and only 6% of hands end with
  anyone still holding one. A bomb takes the trick 78% of the time.
- Early bombs are close calls: even those the agent chooses against 11+ cards gain nothing measurable
  over passing (0.00 ± 0.03).

## Wilds
The agent spends 46% in ordinary bombs, 17% in straight flushes, 11% in full houses, 17% in straights
and tubes, and few in small plays. Spending one on a normal play with 21+ cards, when nothing else
beats the trick, costs 0.40 ± 0.11 levels.

## Partner
- **Do not bomb your partner**: -0.67 levels, -11 pts.
- **Usually let your partner's play stand.** The agent passes about 80%. Overtaking costs 0.27 on
  average when they played K or higher and 0.12 when they played 2-9, so cover only low cards.
- **Beat opponents when a normal play will do it**: +0.09 when they have 21+ cards, +0.34 at 1-5.

## When someone is nearly out
| Situation | Lead | Effect vs best other lead |
|---|---|---|
| Next opponent has 1 card | single | **-0.55 levels, -11 pts** |
| Last opponent has 1 card | single | -0.27 |
| Next opponent has 2 cards | pair | -0.34 |
| Last opponent has 2 cards | pair | -0.22 |
| Partner has 1 card | single | +0.12 (+0.61 in the 42% of cases where the agent chooses it) |
| Partner has 2 cards | pair | -0.13 (+0.43 in the 33% of cases where the agent chooses it) |

## Limits
- This is one self-taught agent, not checked against strong human players. Some habits may be its own quirks.
- What-if effects assume everyone plays like this agent afterwards, and are averages: specific hands differ.
- Average effects include spots where the option is plainly bad, so a negative average means
  "not by default", not "never".
- The agent never sees hidden cards. Turns left after a bomb are a rough estimate.

## Reproduce
Checkpoints are not in git; `models/guandan_v4/best.pt` was trained with `examples/guandan_train.py`.
The general run predates the focused questions, so rerunning it samples different decisions and the what-if
numbers will shift slightly.
```bash
python examples/guandan_insights.py models/guandan_v4/best.pt --hands 32000 --seed 9 --out general.json
python examples/guandan_insights.py models/guandan_v4/best.pt --hands 16000 --seed 21 \
  --only turns "bombs kept" "they have" "partner status" --out bombs.json
python examples/guandan_insights.py models/guandan_v4/best.pt --hands 16000 --seed 22 \
  --only breaking "a player has" "5-6 card" --out leads.json
```
