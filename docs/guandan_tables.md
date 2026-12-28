# Guandan reference tables

The detail behind the [strategy guide](guandan_strategy.md), which is the better place to start.

These numbers are from v5. The stronger v6 gave the same sign on 279 of the 282 effects above 0.05 in a smaller run. Read these
three differently in the light of v6 and the solved endgames:
- v6 breaks up its hand to beat a play far less often, and saves wilds longer.
- "No pairs into 2" is right with cards to spare. In the last few plays it depends on what you think they hold.
- Leading a pair when the next opponent has 1 is worth less than shown (0.0, not +0.16), though still far better than
  a single.

What a strong self-taught agent (`guandan_v5`) does, and what each choice is worth. Every table comes from replaying
the same deal once per option, so strong hands do not flatter a move. Full charts: [guandan_charts.md](guandan_charts.md).

**Evidence.** 480,000 hands and 13.5 million playouts, in two independent halves. Patterns were picked from the first
half; the numbers here are from the second. All 330 effects that were clear in the first half kept their sign.

**Is it GTO?** Close in spirit, not proven. When the agent mixes between moves, they are worth the same to within
0.03 levels, which is what balanced play looks like. But adding search still beats it by about 0.13 levels a hand, so
it is not an exact equilibrium.

**Reading the tables.** *Levels* is the average gain per hand (a win is worth 1 to 3). *Win* is the change in win
chance, in points. *Agent* is how often the agent does it when it can. Errors are 0.01-0.03 levels unless noted.

## The short version
1. **Count your plays.** Work out the fewest plays that empty your hand, then subtract your bombs. Keep that number low.
2. **Lead your lowest cards first**, in a shape that removes a whole play.
3. **Beat an opponent if it uses up a play you needed to make anyway.** If it would leave you with an extra play, pass.
4. **Let your partner's play stand**, unless you can cover a low card and save a play.
5. **Bomb to stop someone with 1-2 cards, or when it leaves you one play from done.** Otherwise mostly wait.
6. **Change your lead to deny**: no singles into 1 card, no pairs into 2, no triples into 3, fewer full houses into 5.

### These rules win games
A player that follows only these rules (an earlier version, without the unstoppable-hand rule), on fresh deals:

| Opponent | Hands won | Levels |
|---|---|---|
| v5, the agent they come from | 51% | -0.20 ± 0.03 |
| v4, the previous agent | 59% | +0.34 ± 0.04 |
| Older scripted heuristic | 74% | +1.15 ± 0.04 |
| Greedy | 94% | +2.49 ± 0.04 |

It wins as many hands as v5 but by less, which suggests v5's edge is mostly in getting *both* partners out early.
Dropping one rule at a time, against v5 (±0.05):

| Rule removed | Levels lost |
|---|---|
| Count your plays | 2.45 |
| Lead low first | 1.26 |
| Bomb only with a reason (instead: whenever nothing else beats it) | 0.89 |
| Pass when beating adds a play | 0.88 |
| Let partner's play stand | 0.18 |
| Deny shapes; feed partner; use spare small bombs | 0.00-0.04 each |

The last group matters in the spots below, but those are rare or the other rules already choose well.

## 1. Count your plays
Count bombs separately, a triple plus a pair as one full house, and use 5-6 card shapes where they save plays.

> **Example.** `3 3 3 3 · 4 5 6 7 8 · T T T J J · Q · K K · A` is one bomb plus five plays: straight, full house, Q, KK, A.
> That is 5 - 1 = **4**.

| Plays added by your move | Cost when leading | Cost when beating an opponent |
|---|---|---|
| 0 | 0.12 | 0.08 |
| 1 | 0.44 | 0.27 |
| 2 | 0.87 | 0.48 |
| 3 | 1.32 | 0.93 |

The agent leads a move that adds nothing 91% of the time.

**What a starting hand is worth** (win chance / chance you go out first):

| Plays | 0 bombs | 1 bomb | 2 bombs | 3 bombs |
|---|---|---|---|---|
| 5 | 38% / 14% | 46% / 22% | 57% / 33% | 68% / 48% |
| 6 | 36% / 12% | 45% / 20% | 54% / 30% | 65% / 43% |
| 7 | 37% / 11% | 44% / 17% | 51% / 26% | 60% / 35% |
| 9 | 35% / 8% | 41% / 12% | 48% / 19% | 58% / 27% |

One more of each on your team, with the rest equal: big joker +0.54, bomb +0.47, small joker +0.33, opening lead +0.23,
one fewer play +0.21, wild +0.13 on top of the bombs or plays it already improves.

*Use it:* with no bombs and 7+ plays you go out first about 1 time in 10, so play to help your partner. With 2+ bombs
and 6 or fewer plays, you are the one to push.

## 2. What to lead
| Your cards | Single | Pair | Triple | Full house | Straight | Tube | Plate |
|---|---|---|---|---|---|---|---|
| 21-27 | 34% | 5% | 0% | 16% | 24% | 15% | 5% |
| 11-20 | 40% | 17% | 5% | 23% | 6% | 6% | 4% |
| 6-10 | 41% | 30% | 10% | 15% | 0% | 1% | 1% |
| 1-5 | 59% | 30% | 9% | - | - | - | - |

**Shape matters less than people think.** When two leads both keep your play count, they usually differ by under 0.1
levels. The real mistake is breaking your plan to lead a favourite shape. Useful tie-breaks:

- **Loose low singles are a fine lead at any stage**, 0.05-0.10 better than most other shapes with 11+ cards.
- **Singles want a joker behind them.** They are how you get the lead back. With 6-10 cards, a single against your best
  other shape is worth -0.08 with no joker, +0.06 with one, +0.15 with two.
- **Straights go early.** Even with other long shapes at 21+ cards, and hard to place later.
- **More triples than pairs? Lead a bare triple and keep the pair** for the next one: +0.30 at 6-10 cards, +0.23 at 11-20.
  A bare triple that wastes a pair is a clear mistake (-0.4 to -0.7).
- **Tubes and plates** are the weakest long leads by 0.05-0.15. Lead them only when they come free.

**Lead low.** Cost of leading higher than your lowest, with 11-20 cards:

| Lead | Single | Pair | Triple | Full house |
|---|---|---|---|---|
| 6-9 | -0.03 | -0.02 | -0.05 | -0.02 |
| T-Q | -0.06 | -0.05 | -0.16 | -0.08 |
| K-A | -0.13 | -0.11 | -0.25 | -0.20 |
| Level card | -0.15 | -0.30 | | -0.55 |
| Joker | -0.19 | -0.51 | | |

With 5 or fewer cards, order stops mattering for singles up to the level card. Still never lead the joker first (-0.22).

**Never lead or break a bomb by choice.** Breaking one to lead costs 1.0-1.4 levels. Leading one costs 0.7-0.8 with 6+ cards.

## 3. Leading against small hands
Value of each lead against your best other shape:

| | Single | Pair | Triple | Full house |
|---|---|---|---|---|
| Next opponent has 1 | **-0.52** | +0.16 | -0.38 | -0.48 |
| Next opponent has 2 | +0.09 | **-0.72** | -0.49 | -0.37 |
| Next opponent has 3 | -0.11 | -0.36 | **-0.87** | -0.34 |
| Next opponent has 5 | -0.05 | -0.15 | -0.52 | -0.57 |
| Last opponent has 1 | **-0.28** | 0.00 | -0.39 | -0.40 |
| Last opponent has 2 | -0.04 | **-0.50** | -0.53 | -0.35 |
| Last opponent has 3 | -0.07 | -0.31 | **-0.75** | -0.38 |
| Partner has 1 | 0.00 | -0.51 | -0.70 | -0.56 |
| Partner has 2 | -0.25 | **-0.07** | -0.72 | -0.68 |

Read down a column: averages include hands where that lead is awkward, so triples and full houses look poor throughout.

- **2 cards means a pair 67% of the time.** Lead singles, and the agent does so half the time.
- **Forced to lead a single into 1 card? Lead your highest**: +0.40 (+7.9 pts) if they are next, +0.16 if they are last.
- **Partner has 1 or 2:** lead a single or pair respectively. Highest does slightly better than lowest (+0.06),
  probably because it stops the opponent between you.
- **The next opponent matters more than the last one.** Your partner can still cover the last one.

## 4. Beating an opponent
Look at what the play does to your count, then at how close they are to going out:

| Cards they have | Saves a play | Costs nothing | Adds a play | Adds two |
|---|---|---|---|---|
| 1 | +0.86 | +0.68 | +0.50 | +0.42 |
| 2 | +0.66 | +0.51 | +0.21 | -0.25 |
| 3-5 | +0.37 | +0.16 | -0.07 | -0.31 |
| 6-10 | +0.33 | +0.12 | -0.18 | -0.47 |
| 11-20 | +0.26 | +0.06 | -0.22 | -0.50 |
| 21-27 | +0.19 | +0.05 | -0.14 | -0.42 |
| *Agent (all)* | *89%* | *65%* | *36%* | *15%* |

**What you beat a single or pair with matters more than its rank:**

| Beat with | Single | Pair |
|---|---|---|
| A matching loose group | **+0.26** | **+0.26** |
| Cards split from the next size up | +0.03 | 0.00 |
| Cards from a triple (single) | +0.05 | |
| Cards from a bomb | -0.24 | -0.36 |

**By shape**
- **Singles and pairs:** contest them (+0.12 to +0.27 at every rank).
- **Full houses and triples:** a small gain (+0.04 to +0.13). Do it when yours is loose.
- **Straights:** neutral up to 9-high, then losing (-0.11 for T-Q, -0.17 for K-A).
- **Tubes:** usually pass (-0.08 to -0.29).

**How high?** Mostly the lowest card that works. Jumping changes little (within 0.05) against 6+ cards, except:
- Do not spend a pair of level cards or jokers early (-0.10 and -0.28 at 21+ cards).
- Against 1-2 cards, use a level card (+0.15). Against 1 card, a joker is right too (+0.17).

**Position.** Beating is worth more when nobody is left to help you: +0.22 when the next opponent played and your partner
has passed, but +0.06 when your partner still acts after you. In the second case, leave close ones to them.

## 5. Bombs
These cover spots where only a bomb beats the play. Rows are plays minus bombs *after* you bomb.

| After bombing | They have 1 | 2 | 3-5 | 6-10 | 11-15 | 16-20 | 21-27 |
|---|---|---|---|---|---|---|---|
| 0 or fewer | | | | **+0.29** | **+0.13** | +0.03 | +0.04 |
| 1 | **+1.50** | **+0.87** | **+0.34** | +0.04 | -0.01 | -0.08 | -0.07 |
| 2 | **+0.78** | **+0.42** | -0.03 | -0.11 | -0.13 | -0.17 | -0.14 |
| 3 | **+0.58** | **+0.34** | -0.09 | -0.13 | -0.18 | -0.17 | -0.18 |
| 4+ | **+0.46** | **+0.20** | -0.07 | -0.18 | -0.18 | -0.22 | -0.20 |
| *Agent bombs* | *88%* | *82%* | *45%* | *32%* | *23%* | *19%* | *22%* |

The agent still bombs about 1 time in 5 against big hands. It picks good spots: when it is at least 90% sure, bombing
gains 0.22 on average. Signs that favour an early bomb:
- **It is small and spare**: a four-card bomb of J or lower.
- **Your partner has already passed.** If they still act after you, wait.
- **The play is a triple, pair or full house**, rather than a straight or a single.
- **You hold another bomb** or are nearly out.

**Which bomb**
- Use your smallest one, except against 1-5 cards, when a bigger one is slightly better (+0.04 to +0.12).
- Prefer a natural bomb to one that spends a wild (-0.11 to -0.45).
- Do not bomb what a normal play beats: -0.23 to -0.37 at every card count.

**Over-bombing** follows the same logic, more sharply: +0.94 against 1 card, +0.76 against 2, +0.09 against 3-5, and
-0.10 to -0.29 against 6 or more. It is also right when at most one play remains after it (+0.22).

**Read the table.** Bombing whenever you are stuck loses 0.89 levels against v5, but breaks even against a player that
bombs rarely, and wins 54% of hands. Strong opponents punish early bombs. Passive ones do not.

## 6. Wilds
57% go into bombs, 14% into straight flushes and 10% into full houses. When only a wild lets you beat a normal play:

| Your cards | Wild vs pass |
|---|---|
| 21-27 | -0.36 |
| 11-20 | -0.17 |
| 6-10 | +0.03 |
| 1-5 | +0.39 |

The exception is when it saves a whole play: then it is +0.27 on average.

## 7. Your partner
Overtaking with a normal play, by what they played:

| They played | Saves you a play | Costs nothing | Adds a play |
|---|---|---|---|
| 2-5 | **+0.14** | -0.16 | -0.52 |
| 6-9 | +0.05 | -0.19 | -0.54 |
| T-Q | -0.04 | -0.17 | -0.50 |
| K-A | -0.15 | -0.30 | -0.51 |
| Level or joker | -0.27 to -0.33 | -0.29 to -0.34 | |

- **With 1-2 cards left, take over** (+0.20). With 3-5 it is even. With more, mostly pass.
- **Do not bomb your partner**: -0.4 to -0.7, and still -0.2 when it nearly empties your hand.

## 8. Reading other players
Only what everyone at the table can see. The usual chance for a hand that size is in brackets. This describes players
like the agent; people may differ.

| You see | They hold a joker | A level card | A pair of Q+ |
|---|---|---|---|
| Opponent passes on a single 2-5 | **13%** (42%) | **39%** (59%) | 83% (81%) |
| Opponent passes on a single 6-9 | **24%** (46%) | 49% (64%) | 88% (85%) |
| Opponent passes on a single T-A | 33% (46%) | 56% (65%) | 89% (86%) |
| Opponent passes on a single level card | **14%** (43%) | 62% (61%) | 85% (83%) |
| Opponent passes on a pair T-Q | 38% (40%) | 49% (55%) | 66% (75%) |
| Leads a high single (T+) | **53%** (32%) | 54% (42%) | 54% (64%) |
| Leads a low single | 49% (40%) | 63% (58%) | 79% (81%) |
| Leads a low triple | **21%** (33%) | **27%** (46%) | 56% (73%) |
| Leads a low pair | 28% (35%) | 45% (50%) | 73% (76%) |

- **Passing on a small or level-card single is the loudest tell**: probably no joker. Your next-highest singles are safer.
- **A pass says almost nothing about bombs.** Bomb chances stay within 5 points of normal.
- **Leading a bare triple or plate hints at no bomb** (45% against 65%, and 66% against 89%).

**What small hands contain**

| Cards left | A bomb | A joker | All one rank |
|---|---|---|---|
| 2 | 0% | 18% | 67% (a pair) |
| 3 | 0% | 27% | 33% (a triple) |
| 4 | 35% | 21% | 35% |
| 5 | 36% | 25% | |
| 6 | 46% | 29% | |
| 8 | 59% | 30% | |
| 10 | 66% | 36% | |
| 15 | 81% | 42% | |

Going from 4 cards to 3 is the moment the bomb threat disappears.

## Limits
- The agent taught itself and has not been tested against strong human players.
- Values assume everyone plays like the agent afterwards. The bombing result shows that can matter.
- Averages include hands where a move is plainly bad. "-0.1" means "not by default", not "never".
- Play counts treat plays as equal, whatever their strength.
- Half the hands included tribute, but tribute choices themselves were not studied.

## Reproduce
Checkpoints and logs are not in git. The log run took about 100 minutes on 4 cores.
```bash
for seed in 1 2; do python examples/guandan_study.py models/guandan_v5/best.pt models/study --hands 240000 --seed $seed; done
python examples/guandan_charts.py models/study --seed 2
python examples/guandan_eval.py rules models/guandan_v5/best.pt --deals 1000 --matches 0
```
