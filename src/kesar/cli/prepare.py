"""Validate dataset sources and create isolated task manifests."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from kesar.data.prepare import prepare_data


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kesar prepare")
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--gbachd", type=Path, required=True)
    parser.add_argument("--old-splits", type=Path, required=True)
    parser.add_argument("--duplicate-pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20241020)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            prepare_data(
                args.primary,
                args.gbachd,
                args.old_splits,
                args.duplicate_pairs,
                args.output,
                args.seed,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
