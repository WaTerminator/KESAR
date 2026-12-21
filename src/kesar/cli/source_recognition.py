"""Smoke-test, train or independently deliver supervised source-only T2."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from kesar.artifacts.serialization import write_json
from kesar.runtime.distributed import distributed_session, gather_objects, synchronize
from kesar.training.config import read_reference_config
from kesar.training.source_recognition import (
    evaluate_source_recognition,
    require_source_smoke,
    run_source_recognition,
    source_run_identity,
    source_smoke_config,
)
from kesar.training.validation import announce_plan, run_quality_checks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("smoke", "train"):
        command = commands.add_parser(phase)
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--task", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if phase == "smoke":
            command.add_argument("--source-pages", type=int)
            command.add_argument("--validation-pages", type=int)
        else:
            command.add_argument("--verified-smoke", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--device", default="cuda:0")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    with distributed_session(torch.device(args.device)) as context:
        if args.phase == "evaluate":
            evaluate_source_recognition(args.run, args.output, context)
            return
        config = read_reference_config(args.config)
        if args.phase == "smoke":
            config = source_smoke_config(config, args.source_pages, args.validation_pages)
        expected = source_run_identity(
            args.task, config, context.world_size, device_type=context.device.type
        )
        if context.primary:
            announce_plan(expected)
        correctness: dict[str, object] = {}
        if args.phase == "train":
            require_source_smoke(args.verified_smoke, args.task, expected)
        elif context.primary:
            correctness = run_quality_checks()
        synchronize(context)
        correctness = gather_objects(correctness, context)[0]
        report = run_source_recognition(args.task, args.output, config, context)
        if args.phase == "smoke" and context.primary:
            write_json(
                args.output / "verification.json", {**report, "correctness_checks": correctness}
            )
        if report["passed"] is not True:
            raise SystemExit("Supervised source learning checks failed; formal T2 remains gated")


if __name__ == "__main__":
    main()
