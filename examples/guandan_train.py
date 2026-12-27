"""Train a Guandan agent by self-play. Every TrainConfig field is a flag."""

import argparse
from dataclasses import fields

from guandan_rl.training import TrainConfig, Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for field in fields(TrainConfig):
        kind = str if field.default is None else type(field.default)
        choices = {"reward": ("levels", "equity"), "mode": ("hands", "matches")}.get(field.name)
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=kind, default=field.default, choices=choices)
    best = Trainer(TrainConfig(**vars(parser.parse_args()))).train()
    print(f"Best checkpoint: {best}")


if __name__ == "__main__":
    main()
