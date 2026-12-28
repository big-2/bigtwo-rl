# Guandan (掼蛋) RL

`guandan_rl` is a sibling of `bigtwo_rl`: its own rules engine, agents and trainer.

## Why it differs from the Big Two stack
| | Big Two | Guandan |
|---|---|---|
| Algorithm | Maskable PPO, 1,365 fixed actions | Deep Monte Carlo: Q(state, action) over the legal moves |
| Reward | individual, cards left | **team**: both partners get the same return |
| Unit of play | independent games | hands linked by levels and tribute |

27 cards plus two wilds make a fixed action list impractical, so each legal move is
encoded as features and scored. This is the approach of the published DanZero agents.

## Rules implemented
- Order: 2..A < level card < small joker < big joker. In straights, tubes and plates
  the level card keeps its natural rank; ace is high or low, no wrap-around.
- Bombs: 4 < 5 < straight flush < 6 < ... < 10 < four jokers. Wilds cannot be jokers.
- A full house may use a pair of jokers as its pair.
- If a player goes out and nobody beats the play, their partner leads.
- The hand ends when three players, or both partners of one team, are out.
- Upgrades: 3 / 2 / 1 levels for partner finishing 2nd / 3rd / 4th. A cannot be skipped.
- Winning: declare at A and finish 1st+2nd or 1st+3rd. Three failures at A drop the
  team to 2 (`ace_failure_limit=None` disables this).
- Tribute: highest non-wild card; return a card of rank 10 or lower. On a double down
  the higher card goes to 1st place and its giver leads; ties favour the player after 1st.
- Anti-tribute: the paying player (or the two payers together) hold both big jokers.
  In a single tribute, a big joker held by the payer's partner does not count.

Regional rules differ, mostly on ties, anti-tribute and A. Those live in `core/match.py`.

Tribute and return cards use fixed rules, not learning (`Agent.choose_return` can be overridden).

## Rewards (`--reward`)
- `levels` (default): +-1/3, 2/3, 1 for winning or losing by 1, 2, 3 levels.
- `equity`: change in match-win probability from the current score, between evenly
  matched teams. It knows that 1st+4th is a failure at A. The assumed 1/2/3-level
  split is `DEFAULT_GAIN_PROBS` in `training/rewards.py`.

`--mode hands` (default) trains on independent hands at random levels, half of them after a
tribute exchange. `--mode matches` plays whole matches with score context; use it with `equity`.

There is no shaping. Teamwork has to come from the shared return.

## Usage
```bash
python examples/guandan_train.py --run-name v1 --minutes 60
python examples/guandan_eval.py models/v1/best.pt heuristic
python examples/guandan_train.py --run-name v2 --init-from models/v1/best.pt --benchmark models/v1/best.pt
python examples/guandan_insights.py models/v2/best.pt --hands 8000 --out insights.json
python examples/guandan_play.py --partner models/v1/best.pt --opponents models/v1/best.pt
```
Training writes `best.pt`, `latest.pt`, `config.json` and `metrics.json` to `models/<run>/`.

## Evaluation
Baselines: `random` < `greedy` (weakest legal move, ignores teams) < `heuristic` (team-aware).
Hand results use duplicate deals: each deal is played twice with teams swapped, so
card luck largely cancels. `avg_levels` is levels won per hand, from -3 to +3.

Strategy findings are in [guandan_strategy.md](guandan_strategy.md), with detail in
[guandan_tables.md](guandan_tables.md). The measured ones come from
`guandan_study.py` (logs decisions and plays out every kind of move; needs the Rust engine) and `guandan_charts.py`
(turns the logs into tables). The `rules` agent plays by the guide's rule list alone.

## Fast engine and search-guided training
`guandan_rs/` is a Rust copy of the rules, features, network inference and self-play loop. Tests check it
against the Python version move for move. Build it once, then train:
```bash
pip install maturin
cd guandan_rs && maturin develop --release && cd ..
python examples/guandan_search_train.py --run-name v5 --teacher models/v4/best.pt \
  --benchmark models/v4/best.pt --minutes 150
```
This follows the AlphaZero idea (search improves the network, which improves the search), with a change
for hidden cards:
1. All seats play with the current network.
2. At sampled decisions, several moves are each tried in the *real* deal, played on for a few decisions, then
   scored by a value network that sees all four hands. That network exists only during training.
3. The playing network, which sees only its own cards, shifts probability towards the better moves.

Averaged over many deals, step 3 weights the hidden hands correctly, so the agent does not learn to rely on
cards it cannot see. Regressing on the look-ahead values instead (`--objective q`) gave no gain in short tests:
good moves differ by less than the noise.

### Results
v5 trained for about 3.7 hours on 4 CPU cores (1.9 million hands), starting from a copy of v4. On fresh deals:

| Opponent | Hands won | Levels per hand |
|---|---|---|
| v4 | 60.2% | +0.64 |
| v3 | 66.5% | +0.97 |
| v2 | 73.2% | +1.32 |
| heuristic | 82.8% | +1.89 |
| greedy | 98.6% | +2.83 |

**v6** continues from v5 with one extra input: the fewest plays and bombs left after each move (`plans=True`). On fresh deals:

| Opponent | Hands won | Levels per hand |
|---|---|---|
| v5 | 57.8% | +0.34 ± 0.01 |
| v4 | 68.1% | +0.98 ± 0.05 |
| heuristic | 84.5% | +1.98 ± 0.05 |
| greedy | 98.2% | +2.85 ± 0.02 |

A second round of training added little, so v6 has levelled off at this network size and compute.

### How exploitable is it?
Train a new player against a frozen one, then compare them on fresh deals. What it gains is a lower bound on how far
the frozen player is from an equilibrium:
```bash
python examples/guandan_search_train.py --run-name exploit --init-from models/v6/best.pt \
  --opponent models/v6/best.pt --benchmark models/v6/best.pt --minutes 40
```
After 40 minutes on 4 cores: 0.106 ± 0.008 against v5, 0.003 ± 0.007 against v6 (40,000 hands each).

## Solving endgames
`Endgame` in the Rust engine finds an equilibrium for a late position with hidden cards, using counterfactual regret
minimisation (CFR+). It then computes each player's exact best reply, so every solution carries a certificate of how much anyone could still gain.
```bash
python examples/guandan_endgames.py models/v6/best.pt models/v5/best.pt --hands 1000 --seed 1 --max-nodes 40000 \
  --out reads.npz                # add --uniform to ignore what earlier plays say about hidden cards
python examples/guandan_endgame_report.py --blind blind.npz --reading reads.npz --names v6 v5
```
Results: [guandan_endgames.md](guandan_endgames.md). It handles up to 16 cards in total and 8 in one hand, ignores suits, and skips
spots where a straight flush is possible.

`agents/lock.py` proves when a hand cannot be stopped. `LockAgent` adds that to any agent; `rules` uses it already.

### Search during play
`engine.evaluate(..., search_a=(candidates, worlds, depth, temperature, prior))` deals the unseen cards at random
`worlds` times, tries the top moves in each, and picks the best `average result + prior * network score`.
The prior is essential: with `prior=0`, simulation noise makes play much worse (-0.62 levels per hand).
v5 with search against v5 without, 3,000 hands each (+-0.025):

| Setting | Levels per hand |
|---|---|
| (4, 16, 0, 0, 0.1) | +0.02 |
| (4, 64, 0, 0, 0.1) | +0.02 |
| (4, 16, 2, 0, 0.1) | +0.05 |
| (4, 16, 4, 0, 0.1) | +0.13 |
| (4, 16, 4, 0, 0.06) | +0.12 |
| (4, 16, 10, 0, 0.1) | +0.15 |
| (4, 48, 4, 0, 0.06) | +0.05 |

The last two used different deals. Looking 10 decisions ahead costs twice as much as 4 for no clear gain, and
sampling more worlds did not help.

For v6, (4, 16, 4, 0, 0.1) still gains +0.11 ± 0.02 over v6 without search.

Only `evaluate` supports this so far; `guandan_play.py` uses the network alone.

Checkpoints from both trainers work everywhere (`guandan_eval.py`, `guandan_play.py`, `guandan_insights.py`).

## Overfitting warning
All ~40 decisions in a hand share one target, so the network can memorise hands instead
of learning values. With 1.5 updates per sample, a 4-iteration window and lr 3e-4, play
stopped improving after about a minute. Watch `loss` against `fresh_loss` (loss on hands
not yet trained on): they should stay close. The defaults use a larger window, fewer
updates, a lower learning rate, suit-swap augmentation (D/C/S are interchangeable) and
averaged weights.

## Web game (`guandan_web/`)

A practice table that runs entirely in the browser: the Rust engine compiled to WebAssembly plus the
networks as half-precision files (v6 is 4 MB). There is no server. `guandan_web/site/` is self-contained: serve it from any static host.
It is its own service, separate from the Big Two site: on Vercel, a project of its own with `guandan_web/site` as
the root directory (settings are in `site/vercel.json`; no build step, no environment variables).

- **Play**: single hands or a full match from 2 to A with tribute, partner at the top, four bot strengths
  (v6 beats v4, v2 and v1 in 68%, 81% and 93% of hands).
- **Coach**: compares each move with v6. Moves v6 gives under 4% are replayed against its choice in 150
  sampled deals. They are called mistakes only if they cost over 0.1 levels and over two standard errors.
  The samples treat every split of the unseen cards as equally likely, whatever players' passes suggest.
- **Drills**: positions from fresh v6 games where its first choice is above 70%, plus counting plays.
- **Progress**: kept in the browser, and in the page's private database when hosted as a claude.ai artifact.

```bash
python -m http.server 8000 -d guandan_web/site   # play locally
guandan_web/build.sh                             # rebuild engine.wasm (needs the wasm32-unknown-unknown target)
python guandan_web/export_net.py models/guandan_v6b/best.pt guandan_web/site/nets/v6.json
guandan_web/tests/run.sh                         # engine against Python, plus match scoring and coaching rules
```
