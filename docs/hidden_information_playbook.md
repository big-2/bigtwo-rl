# Playbook: bots for hidden-information games

How we built the Big Two bots, written so it can be reused for similar games. Numbers are from Big Two; "win rate" is one
bot against three copies of an opponent, so 25% is break-even.

## The recipe in one paragraph
Write a decent rule-based player. Use it to simulate the rest of the game from random guesses of the hidden cards, and pick
the move that wins most often (PIMC search). If you need a faster bot, train a network to copy the search player. Reach for
reinforcement learning after that, not before, and judge everything on fresh deals against a fixed set of opponents.

## Does it fit your game?
| Game trait | Search fits | Search struggles |
|---|---|---|
| What is hidden | Dealt cards, shrinking as play goes on | Secret choices, or little ever revealed |
| Why you win | Tempo, combinations, card strength | Bluffing and staying unpredictable |
| Length | Short enough to simulate thousands of times a second | Very long, or slow to simulate |
| Examples | Tien Len, Dou Dizhu, Hearts, Spades, Gin Rummy | Poker, Liar's Dice, Coup |

PIMC plays each guess as if all cards were face up. So it never values hiding or gathering information, it cannot bluff on
purpose, and it can assume it will later know which guess was true. For the right-hand column, start with
counterfactual regret minimisation (CFR) or search over belief states instead.

## Steps

### 1. Get the rules right first
- Use one implementation of the rules for engine, legal moves, training and production, or test that they agree.
- Seed the deal, and give every bot only what a real player can see. Pass it a view object, never the game state.
- Keep the full public history: cards played, passes, cards left.

*Here:* fixing reward credit, move memory and illegal passes took the same PPO setup from 20% to 36% against greedy, with no new method.

### 2. Write a rule player
A short set of sensible rules (keep pairs together, lead combinations, block a player about to go out) pays off three times: as
a baseline, as the simulator's policy, and as the definition of an "obvious" move.

### 3. Add PIMC search
For each decision:
1. Deal the unseen cards at random, respecting how many each opponent holds.
2. For every sensible move, play that deal to the end with the rule player in all seats.
3. Repeat about 40 times, using the same deals for every move so luck cancels out.
4. Play the move with the best average result.

Spend effort in this order: playout policy, then which moves to consider, then number of deals. More than 40 deals gained nothing here.

| Search variant | How it guesses and plays out | vs production basic bot | Time per move |
|---|---|---|---|
| `pimc_v1` | 16 random deals, greedy playouts | 44% | ~15 ms |
| `pimc_v2` | 16 deals from a learned belief model, learned playouts | 55% | ~200 ms |
| Strategist | 40 random deals, rule playouts | **65%** | ~10-20 ms |

The variants also differ in deal count, scoring and candidate moves, so this does not isolate the playout policy. It does
show that a cheap, sensible playout can beat a learned one.

### 4. Copy the search into a network, if speed matters
Record the search player's decisions and train a masked policy to predict them. Ours keeps most of the strength: 54% against
the production basic bot at under 1 ms a move, versus 65% for the search it copied.

### 5. Then try reinforcement learning
- PPO from scratch gave our weakest bots: 36% against the production basic bot after the fixes, at 300k steps.
- Self-play PPO started from the copied network made it worse against greedy (61% to 53-54%) in 1.2M steps.
- Ideas we have not tested in this work: use search inside training (expert iteration), or train a value network to cut playouts short.

Mask illegal actions, credit the final result to every decision a player made, and never let values leak between games.

### 6. Shape style within a budget
Among moves within a few points of the best estimated win chance, prefer the one with the style you want. Here `flair=0.06`
favours keeping combos and 2s. Up to about 0.1 cost nothing; 0.2 cost win rate. Never trade away a move that wins in every deal.

### 7. Measure so you can trust it
- Rotate seats, use fresh deals, and report the margin: at 1,000 games it is about +/-3 points.
- Play **both directions**: A against a table of B, and B against a table of A. They are not mirror images. Strategist scores
  34% against three `pimc_v2`, yet `pimc_v2` still scores 23% against three Strategists.
- Keep a pool of varied opponents. Beating one baseline can hide weaknesses.
- Benchmark what is actually deployed, through the production engine and settings.
- Measure style separately from strength (see [strategy_and_creativity.md](strategy_and_creativity.md)).

### 8. Ship it
- Port, then prove it: same state and seed must give the same move. Ours matched 1,818 of 1,818 decisions.
- Check the slowest moves against the server's timeout, not only the average.
- Put the bot behind a setting so you can roll back without a code change.

## What to replace for a new game
| Piece | Big Two version | Yours |
|---|---|---|
| Rules and legal moves | `core/bigtwo.py`, `core/action/` | New engine |
| Player's view | `PlayerView` in `agents/view_agent.py` | Same idea, new fields |
| Rule player | `rule_move` in `agents/rule_agent.py` | New rules |
| Guessing hidden cards | `SearchAgent.deal` | Same, plus anything known (suits a player cannot follow, bids) |
| Score of a finished game | Win = 1, small penalty per card left | Points, tricks or chips |
| Search loop | `SearchAgent.evaluate` | Mostly unchanged |
| Style | `_potential` in `agents/search_agent.py` | What "clever" looks like in your game |
| Arena and metrics | `evaluation/` | Arena structure carries over; metrics are new |

If players' actions reveal a lot about their hands (bidding, declining to follow), weight the guesses by how likely those
actions were. Test it: in Big Two, inferring hands from passes gained nothing.
