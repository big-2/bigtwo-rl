# bigtwo-rl

Bots for Big Two: search, imitation learning and reinforcement learning, with an arena to compare them.

The strongest is a search player (`SearchAgent`, "Strategist"), which guesses the hidden cards, plays each move out and keeps
the best. A small network trained to copy it plays in under 1 ms.

- [Current bots, results and metrics](docs/strategy_and_creativity.md)
- [Playbook for other hidden-information games](docs/hidden_information_playbook.md)
- [PPO training runbook](docs/training_and_evaluation_repro.md)
- [Model service contract](docs/model_service_contract.md)

The bots players face are served from `bigtwo-bot-svc`; the game server is `bigtwo-svc`.
