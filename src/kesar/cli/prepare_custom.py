"""Prepare validated KESAR task manifests from custom source/target JSONL inputs."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from kesar.data.custom import prepare_custom_task


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kesar prepare-custom", description=__doc__)
    parser.add_argument("--task", required=True, help="Task directory name (matches config.task)")
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="JSONL of character- and line-annotated source pages",
    )
    parser.add_argument(
        "--target",
        type=Path,
        required=True,
        help="JSONL of line-annotated target pages (without character boxes)",
    )
    parser.add_argument(
        "--target-test",
        type=Path,
        help="Optional JSONL of held-out target test pages (annotated or image-only)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Root directory where <output>/<task>/ manifests will be created",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20241020)
    args = parser.parse_args(argv)
    report = prepare_custom_task(
        args.task,
        args.source,
        args.target,
        args.output,
        target_test_manifest=args.target_test,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
