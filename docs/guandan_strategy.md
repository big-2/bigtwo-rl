# Guandan: how close to perfect play, and what it teaches

Every tip carries a label for how much you can trust it:

- **Proven**: true against any opponents, whatever they hold.
- **Solved**: from 3,810 late endgames (16 or fewer cards left in total) worked out to within about 0.01 levels of
  equilibrium. Holds whether players read each other not at all or perfectly.
- **Measured**: from replaying the same deals once per option, 480,000 hands with agent v5 and 120,000 with the
  stronger v6. Every one of the 270 effects that was clear for both pointed the same way.

*Levels* are what a hand is worth: 1 to 3 for the winning team.

## The guide on one page
1. **Count plays, not points.** Fewest plays to empty your hand, minus your bombs. Lower it every turn. *Measured*
2. **Beat an opponent only with a play you needed to make anyway.** *Measured*
3. **Be patient while everyone has lots of cards, ruthless once someone has 1 or 2.** *Measured, solved*
4. **Lead low, from cards that do not fit anything else.** *Measured*
5. **Never lead the single an opponent with 1 card needs.** If you must, lead your highest. *Solved, measured*
6. **Leave your partner's play alone** unless their card is low and yours saves a play. *Measured*
7. **Know when you cannot be stopped**, and then stop thinking about anything else. *Proven*

## The proven part: when nobody can stop you
Sort your remaining plays:
- **Stoppers**: bombs bigger than any bomb the unseen cards could make. An *equal* one is not enough.
- **Safe plays**: others that no unseen cards can beat.
- **Weak plays**: everything else.

> **If you have the lead and your weak plays are at most your stoppers plus one, you will go out.** Nothing the others
> hold or do can change that.

Play it in this order: safe plays, then weak plays one at a time, taking the lead back with a stopper whenever one is
beaten. Keep one weak play for the very end.

**Example.** You lead with `7`, `9 9` and `K K K K`, and nobody can still have a bigger bomb. That is two weak plays and
one stopper. Lead the 7. If it is beaten, bomb, then go out with the nines. If it is not, bomb anyway, then the nines.

*Why it works:* a weak play costs you the lead at most once, a stopper always buys it back, and your last play does not
need buying back.

- One weak play more and it can fail, so the count matters exactly.
- It comes up about once a hand, usually with around 4 cards left.
- Adding it to a player who follows simple rules gains 0.04 levels a hand (±0.01). v5 already plays almost all of them.

**Also proven: a player with 4 cards can only go out in one play with a bomb.** No normal play has four cards. So do
not worry about which shape you lead them; worry about the bomb, which they have about 4 times in 10.

## The intuition

### Plays are the clock
A hand is a race to run out of *plays*, not cards. Every wasted play costs about 0.4 levels when you lead and 0.3 when
you beat someone. Two wasted plays cost about twice that. Most other decisions are small: when two leads both keep your
count, they usually differ by less than 0.1.

A bomb is worth a play because it gives back the lead: it cancels one play that would have lost it. That is why you
subtract bombs, and why breaking one to lead is one of the costliest mistakes (1.0 to 1.4 levels).

### Beating a play is only good if it is free
| They have | It saves you a play | Costs nothing | Adds a play | Adds two |
|---|---|---|---|---|
| 1-2 cards | beat | beat | beat | usually beat (1 card) or pass (2) |
| 3-10 | beat | beat | about even at 3-5, then pass | pass |
| 11 or more | beat | small gain | pass | pass |

**This is the biggest thing the stronger agent changed.** Against someone with 21+ cards, v5 broke up its hand to win a
trick 44% of the time when that added a play. v6 does it 15% of the time. When it added two, 27% became 2%.
If you copy one habit, make it this one: winning a trick early is not worth damaging your hand.

### Bombs buy time, so spend them when time is short
| They have | What to do |
|---|---|
| 1-2 cards | Bomb. Worth +0.2 to +1.5, more the closer you are to done |
| 3-5 | Bomb if your plays minus bombs drops to 1 or less |
| 6 or more | Bomb if you then have at least as many bombs as other plays; otherwise mostly wait |

In solved endgames where you can bomb, bombing gains 0.6 to 0.8 on average and is the wrong choice less than 5% of the
time. With full hands it is the other way round: it usually loses 0.2. **The same bomb is a mistake early and close to
automatic late.**

Use your smallest bomb. Do not bomb what a normal play can beat (-0.3).

### When someone is nearly out, passing is the expensive move
Passing when you could beat an opponent, in solved endgames:

| Whose play | They have 1 | 2 | Just went out |
|---|---|---|---|
| Next opponent | **-1.1 to -1.4** | -0.7 | -1.1 to -1.2 |
| Last opponent | **-1.0 to -1.2** | -0.7 to -0.9 | -0.6 to -0.8 |

*Why:* if nobody beats them they lead again, and with 1 card that is the end. Beat them even if it wrecks your plan.
If they have just gone out, winning the trick stops their partner from getting a free lead.

### What to lead into a small hand
- **1 card: anything but a single** (-0.6 to -0.7 solved, -0.4 to -0.5 measured for the next opponent). A pair is the
  usual answer.
- **Only singles left? Highest first** (+0.3 solved, +0.4 measured). Make them need the best card in the deck.
- **2 cards: a pair is risky while you still have choices** (-0.6 to -0.7), since they hold a pair more than half the
  time. In the last few plays there is no fixed rule: it depends on what you think they have. If the pair
  gets you nearly out, lead it.
- **5 cards: avoid full houses** (-0.6).
- **Partner has 1 or 2: feeding them is fine, not magic.** At best it breaks even with your other leads, and in solved
  endgames your own pair or triple was better than a single for a partner with 1 card.
- **Worry most about the next opponent.** Your partner can still cover the one before you.

### Leading the rest of the time
- Loose low singles are good leads at any stage, better with a joker behind them to win the lead back.
- Long shapes such as straights go early, while others still have to break their hands to beat them.
- More triples than pairs? Lead a bare triple and save the pair (+0.2 to +0.3).
- Save level cards, jokers and wilds. A wild used just to win a normal trick costs 0.2 to 0.5 with 11+ cards in hand.
  Most wilds belong in bombs and straight flushes. v6 saves them even more than v5.

### Partner
- Take over a 2-5 if it saves you a play. Above 9, let it stand.
- With 1-2 cards left yourself, take over.
- Never bomb your partner (-0.7).
- With no bombs and 7+ plays you go out first 1 time in 10. Your job is to help. With 2 bombs and 6 or fewer plays,
  your partner should be helping you.

### Reading
- An opponent who passes on a small single, or on a level card, probably has no joker (about 15% against 43%).
- A pass says almost nothing about bombs.
- 2 cards are a pair 53-67% of the time. 3 or fewer cards cannot be a bomb.

## How close is this to GTO?
**Closer, but not there, and nobody can prove it for the full game.** With four players in two teams that cannot see
each other's cards, the full game is far too big to solve. What can be shown:

| Test | v5 | v6 |
|---|---|---|
| Against each other | | **+0.34 ± 0.01**, wins 57.8% |
| An opponent trained 40 minutes only to beat it gains | 0.106 ± 0.008 | **0.003 ± 0.007** |
| The same agent, thinking ahead during play, gains | 0.13 ± 0.03 | 0.11 ± 0.02 |
| Solved endgames, perfect reads: no player can gain 0.01 | 96.9% | 97.6% |
| Solved endgames, no reads: no player can gain 0.01 | 55.1% | 58.1% |

- **v6 is still at least 0.11 levels a hand from perfect.** That is the most any test found, so the true gap may be larger.
- The training test found no weakness in v6, but 40 minutes is a modest attempt.
- v6 and v5 are nearly equal in endgames, so v6's gain comes earlier in the hand, mostly from patience.
- The "no reads" row is harsher because the agents do read plays, and that solver ignores them.

**Do you need to bluff or mix?** Hardly. In solved endgames, always playing one best move was still an equilibrium in
98.0% of cases without reads and 99.8% with them. Late in the hand at least, counting and timing matter more than deception.

## Do the rules work?
A player using only these rules (`rules` in `guandan_eval.py`), 3,000 fresh hands each:

| Opponent | Hands won | Levels |
|---|---|---|
| v6 | 45% | -0.45 ± 0.03 |
| v5 | 53% | -0.10 ± 0.03 |
| v4 | 59% | +0.37 ± 0.03 |
| Older scripted heuristic | 75% | +1.21 ± 0.03 |

"Lead your longest play first" looked great in solved endgames (+0.4) but gained nothing as a rule. Long plays look good
because they lower your count, which rule 1 already covers.

## Limits
- Only the first section holds against everyone. The rest assumes sensible opponents, and none of it was tested on
  strong human players.
- Solved endgames ignore suits, and spots with a possible straight flush were left out.
- A passive table punishes early bombs less than these agents do.
- Tribute choices were not studied.

More detail: [reference tables](guandan_tables.md), [all charts](guandan_charts.md), [solved endgames](guandan_endgames.md).
The proof is in `guandan_rl/agents/lock.py`.
