"""Command-line entry points for training, inference, and evaluation."""

import argparse
from importlib import import_module
import sys


COMMANDS = {"train": "training.cli", "infer": "inference", "eval": "evaluation.cli",
            "eval-single": "evaluation.single_view.cli", "table2": "evaluation.table2"}


def main():
    parser = argparse.ArgumentParser(prog="calibanyview")
    parser.add_argument("command", choices=COMMANDS)
    if len(sys.argv) <= 1 or sys.argv[1].startswith("-"):
        parser.parse_args()
        return
    args = parser.parse_args(sys.argv[1:2])
    import_module(f".{COMMANDS[args.command]}", __package__).main(sys.argv[2:])


if __name__ == "__main__":
    main()
