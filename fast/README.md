# fast: Rust simulator and self-play training

Production rules, about 4,000 search-bot games in a second on four cores. A small network estimates the chance of winning
after each move and plays the best one, with no search.

```bash
cargo build --release
./target/release/fast n:run/n256_30.net s:40:0.06:0 20000   # one network vs three Strategists
python train.py 256 30                                      # learn from Strategist games, then self-play
python train_larger.py 512 30 run/n256_30.net b512 8        # bigger network taught by the small one
```

Bots: `n:<file>` network, `s:<deals>:<flair>:<memory>` Strategist (memory 0 = all played cards, 1 = only Q/K/A/2, its own
and the table, 2 = sees every hand), `rule`, and `basic` (production Easy/Medium/Hard).

Use each recorded position about once. Reusing them made a 512-wide network memorise games and play worse (34% vs Strategist).

## What did not improve on `b512_30.net`

One hero against three `b512_30.net`; 25% is break-even.

| Idea | Win rate |
|---|---|
| Look ahead to the hero's next turn (`h:<net>:4:32:next:0` and two other settings) | 25.4-25.8% ±1 |
| Play 3 options to the end, 32 deals | 24.8-25.5% ±1.2 |
| Play 3 options to the end, 100 deals | 26.9% ±1.7 (best of six tries, very slow) |
| 26 million more positions, same network | 25.1% ±0.3 |
| Same, also seeing what opponents passed on | 25.2% ±0.3 |
| Same, 1024 wide | 25.4% ±0.3 |

Pass information clearly improves win prediction (held-out loss 0.4224 vs 0.4244) but not the choice of move. The last
three rows come from `screen_variants.sh`.

`b512_30.net` is served as Expert (`strategist_v2`) by `bigtwo-bot-svc`. "Strategist" below is the older search bot, `strategist_v1`.

| One player vs three | Strategist | rule | basic |
|---|---|---|---|
| **Network, 512 wide** (`b512_30.net`) | 38.8% | 51.5% | 67.5% |
| Network, 256 wide | 36.6% | 47.6% | 64.0% |
| Strategist | 25% | 49.9% | 64.4% |

Strategist wins 14.9% against three of the 512-wide networks and 16.1% against three of the 256-wide ones. 25% is break-even; margins are under about 1 point.

## Balanced bot: wins and cards left

Scoring for a series of games: **points = 10 x wins - cards left**. The training reward is the same idea measured against
the table: `pot / 4 - own cards left + bonus * (won - 1/4)`, where everyone pays their cards left into the pot.

```bash
python train_money.py 12 24 win12 run/b512_30.net   # win bonus in cards, rounds, tag, starting network
```

`balanced_12.net` was trained with a bonus of 12. Results per 20 games, 40,000 games per matchup:

| Bot | vs 3 `b512_30`: wins / cards / points | vs 3 rule | vs 3 basic |
|---|---|---|---|
| Pure money (bonus 0, stopped after round 6) | 4.0 / 68 / -28 | 7.8 / 43 / +35 | 10.7 / 34 / +73 |
| Bonus 8 (round 36) | 4.7 / 74 / -26 | 9.6 / 43 / +53 | 12.6 / 31 / +95 |
| **Bonus 12** (`balanced_12.net`) | 4.8 / 77 / -29 | 9.8 / 44 / +54 | 12.7 / 32 / +95 |
| Bonus 20 | 4.9 / 80 / -32 | 9.9 / 45 / +54 | 13.0 / 33 / +97 |
| Win only (`b512_30.net`) | 5.0 / 99 / -49 | 10.4 / 56 / +48 | 13.5 / 38 / +97 |

The arena also prints the share of 50-game sessions in which the hero has the lowest card total: 79.5% for
`balanced_12.net` against three `b512_30.net`, where 25% is break-even.

Mixed table, wins and total cards left (`./target/release/fast table <bot,bot,bot,bot> <games> [seed]`, seats shuffled every
game), average per 1,000 games over 100,000 games:

| Bot | Wins | Cards left |
|---|---|---|
| `balanced_12.net` | 306 | 3,126 |
| `b512_30.net` | 332 | 4,050 |
| Strategist | 234 | 4,884 |
| rule | 128 | 3,701 |
