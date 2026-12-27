"""Search-guided self-play training on the Rust engine. Every SearchConfig field is a flag."""

import argparse
from dataclasses import fields

from guandan_rl.training.search_trainer import SearchConfig, SearchTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for field in fields(SearchConfig):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default)
    best = SearchTrainer(SearchConfig(**vars(parser.parse_args()))).train()
    print(f"Best checkpoint: {best}")


if __name__ == "__main__":
    main()
