import argparse
import json
from pathlib import Path

from .environment import probe


def main():
    parser = argparse.ArgumentParser(prog="cml")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("probe")
    command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(probe(args.out), indent=2))


if __name__ == "__main__":
    main()
