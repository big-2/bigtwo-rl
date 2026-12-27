# fast: Rust simulator and self-play training

Production rules, about 4,000 search-bot games in a second on four cores. A small network estimates the chance of winning
after each move and plays the best one, with no search.

```bash
cargo build --release
./target/release/fast n:run/n256_30.net s:40:0.06:0 20000   # one network vs three Strategists
python train.py 256 30                                      # learn from Strategist games, then self-play
python train_larger.py 512 24                               # bigger network taught by run/n256_30.net
```

Bots: `n:<file>` network, `s:<deals>:<flair>:<memory>` Strategist (memory 0 = all played cards, 1 = only Q/K/A/2, its own
and the table, 2 = sees every hand), `rule`, and `basic` (production Easy/Medium/Hard).

Work in progress: experiment code, not yet served by `bigtwo-bot-svc`.

| One player vs three | Strategist | rule | basic |
|---|---|---|---|
| Network, 256 wide | 36.6% | 47.6% | 64.0% |
| Strategist | 25% | 49.9% | 64.4% |

Strategist wins 16.1% against three of these networks. 25% is break-even; margins are under about 1 point.
