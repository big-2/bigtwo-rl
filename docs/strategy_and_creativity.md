# Strategy bots, creativity metrics and dashboard (Dec 2026)

The general method, for reuse in other games: [hidden_information_playbook.md](hidden_information_playbook.md).

## Against production
Played on the `bigtwo-svc` engine with its rules, one bot vs three copies (25% = break-even; 400-1,000 games each, about
±3-5 points):

| Bot | Served as | vs Easy/Medium/Hard | vs AI | vs `pimc_v1` | vs `pimc_v2` |
|---|---|---|---|---|---|
| Strategist | `strategist_v1` | 65% | 46% | 44% | 34% |
| `pimc_v2` (belief search) | previous Expert | 55% | | | |
| Fast network | not served | 54% | 39% | 36% | |
| `pimc_v1` (greedy search) | older Expert | 44% | 33% | | |
| PPO model | AI | 33% | | 16% | |

`pimc_v2` scores 23% against three Strategists. The Strategist here is `SearchAgent` using production's hand ordering. The
harness for these runs is not in the repo yet. The served version (`bigtwo-bot-svc`, `strategist/`) also always takes a move
that wins in every deal; it scored 63% against Easy/Medium/Hard over 1,000 other deals, where this one scored 64%.

## Bots
- `SearchAgent` (strongest, ~8 ms/move): deals the unseen cards at random 40 times, plays each legal move out with
  rule play, keeps the best. Uses only what a player can see. `flair` (default 0.06) lets it prefer moves that keep
  five-card combos and 2s when they are within 6 points of the best estimate.
- Fast network (<1 ms/move): a 412-input policy trained to copy the search player.
- `RuleAgent`: hand-written reference, and the definition of an "obvious" move.

Win rate, one bot vs three copies (600 games, fresh deals, 25% = break-even, about ±4 points):

| Bot | vs greedy | vs rule-based | vs bug-fixed PPO | vs original PPO |
|---|---|---|---|---|
| Search, flair 0.06 | 66% | 46% | 50% | 60% |
| Fast network | 59% | 36% | 44% | 55% |
| Bug-fixed PPO, 300k steps | 36% | 19% | | |
| Original PPO, 300k steps | 20% | 13% | | |

## Reproduce
```bash
for s in 1 2 3 4; do python examples/make_search_games.py --games 1700 --seed $s --out data/s$s.npz & done; wait
python examples/train_strategic.py --data data/s*.npz --run-name strategic
python examples/strategy_dashboard.py --bot "Strategist=search:40" --bot "Fast network=models/strategic/cloned.zip" \
  --games 600 --out reports/strategy.html
```
Add earlier checkpoints with `--reference "Name=path.zip"`; append `:legacy` for ones trained before these fixes.

## Metrics
Defined in `bigtwo_rl/evaluation/creativity.py`; the dashboard lists each definition. Headline ones: wins with a creative
play, big 2 then combo to win, saved combos, holding back, and how much win chance unexpected moves gain over the obvious one.
The gain is judged with rule-based continuations, the same ones search plans with, so read it beside win rates.

## Fixed
- Terminal rewards reached only a player's last turn, and values leaked into the next game.
- The mask let the leading player pass, which the engine rejected.
- Move history kept only five moves, so played-card features forgot most of the game.
- The engine and mask disagreed on some hands; the engine now validates with the mask's rules.
- `reset(seed)` did not control the deal.

Checkpoints trained before this change saw different inputs and should be retrained or run as `:legacy`.

## Tried, no gain
More than 40 deals per move; inferring hands from passes; tweaked playout rules; 1.2M self-play PPO steps after copying
(53-54% vs greedy, down from 61%).

## Known gaps
- This repo's rules differ from production: production allows A-2-3-4-5 and 2-3-4-5-6 straights, breaks tied straights by
  suit, and ranks flushes and straight flushes by suit first. Align them before training again.
- `serve_model.py` receives no move history, so a served network plays without its memory of played cards.
