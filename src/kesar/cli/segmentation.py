"""Command-line entry points for B1 segmentation smoke, training and delivery."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from kesar.artifacts.serialization import write_json
from kesar.cli.selection import add_segmentation_arguments, selected_segmentation
from kesar.diagnostics.reuse import export_baseline
from kesar.inference.config import INITIAL_DECODE, read_profile
from kesar.runtime.distributed import (
    distributed_session,
    gather_objects,
    synchronize,
)
from kesar.training.config import read_reference_config
from kesar.training.segmentation import (
    evaluate_saved,
    run_identity,
    run_segmentation,
    structure_budget,
)
from kesar.training.validation import announce_plan, require_training_smoke, run_quality_checks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for name in ("smoke", "train"):
        command = commands.add_parser(name)
        command.add_argument("--device", default="cuda:0")
        command.add_argument(
            "--profile", type=Path, help="Validation and teacher scales (default 768 and 960)"
        )
        command.add_argument(
            "--stop-after-epoch", type=int, help="T3 ceiling within the original schedule"
        )
        command.add_argument(
            "--validate-every", type=int, default=1, help="T3 validation cadence in epochs"
        )
        command.add_argument("--task", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "train":
            command.add_argument("--verified-smoke", type=Path, required=True)
    add_segmentation_arguments(
        commands.add_parser("baseline", help="Replay selected T3 on full validation data")
    )
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--device", default="cuda:0")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    with distributed_session(torch.device(args.device)) as context:
        if args.phase == "evaluate":
            evaluate_saved(args.run, args.output, context)
            return
        decode = (
            INITIAL_DECODE
            if args.profile is None
            else read_profile(args.profile, args.task.resolve().name).decode
        )
        if args.phase == "baseline":
            export_baseline(args.task, selected_segmentation(args), decode, args.output, context)
            return
        config = read_reference_config(args.config)
        budget = structure_budget(config, args.stop_after_epoch, args.validate_every)
        expected = run_identity(
            args.task,
            config,
            context.world_size,
            decode=decode,
            validate_every=budget.validate_every,
            device_type=context.device.type,
        )
        if context.primary:
            announce_plan(expected)
        correctness: dict[str, object] = {}
        if args.phase == "train":
            require_training_smoke(args.verified_smoke, expected)
        elif context.primary:
            correctness = run_quality_checks()
        synchronize(context)
        correctness = gather_objects(correctness, context)[0]
        report = run_segmentation(args.task, args.output, config, context, decode, budget)
        if args.phase == "smoke" and context.primary:
            write_json(
                args.output / "verification.json", {**report, "correctness_checks": correctness}
            )
        if report["passed"] is not True:
            raise SystemExit("Segmentation checks failed; formal training remains gated")


if __name__ == "__main__":
    main()
