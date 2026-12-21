"""Verify frozen models and train or evaluate B1/B2 character recognition."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from kesar.artifacts.serialization import object_mapping, text_value, write_json
from kesar.artifacts.weights import (
    inspect_recognition_source,
    read_object,
)
from kesar.cli.selection import add_segmentation_arguments, selected_segmentation
from kesar.diagnostics.reuse import require_reuse, verify_reuse
from kesar.inference.config import read_profile
from kesar.runtime.distributed import distributed_session, gather_objects, synchronize
from kesar.training.config import read_reference_config
from kesar.training.recipes import Recipe
from kesar.training.recognition import evaluate_saved, run_identity, run_recognition
from kesar.training.validation import announce_plan, require_training_smoke, run_quality_checks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("verify", "smoke", "train"):
        command = commands.add_parser(phase)
        add_segmentation_arguments(command)
        if phase == "verify":
            command.add_argument("--baseline", type=Path, required=True)
        else:
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--verified-reuse", type=Path, required=True)
            command.add_argument(
                "--recipe", type=Recipe, choices=(Recipe.B1, Recipe.B2), default=Recipe.B1
            )
            command.add_argument(
                "--recognition-run",
                type=Path,
                help="Verified full-data B1 or source-only parent providing T2 for B2",
            )
        if phase == "train":
            command.add_argument("--verified-smoke", type=Path, required=True)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--device", default="cuda:0")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--profile", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    with distributed_session(torch.device(args.device)) as context:
        if args.phase == "evaluate":
            identity = object_mapping(
                read_object(args.run / "run.json")["identity"], "recognition identity"
            )
            task = Path(text_value(identity["task"], "recognition task"))
            evaluate_saved(
                args.run, args.output, read_profile(args.profile, task.name).decode, context
            )
            return
        source = selected_segmentation(args)
        decode = read_profile(args.profile, args.task.resolve().name).decode
        if args.phase == "verify":
            verify_reuse(args.task, source, args.baseline, decode, args.output, context)
            return
        require_reuse(
            args.verified_reuse,
            args.task,
            source,
            decode,
            context.world_size,
            device_type=context.device.type,
        )
        config = read_reference_config(args.config)
        pretrained = (
            inspect_recognition_source(args.recognition_run, args.task)
            if args.recognition_run is not None
            else None
        )
        expected = run_identity(
            args.task,
            config,
            source,
            decode,
            context.world_size,
            args.recipe,
            pretrained,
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
        report = run_recognition(
            args.task, args.output, config, source, decode, context, args.recipe, pretrained
        )
        if args.phase == "smoke" and context.primary:
            write_json(
                args.output / "verification.json", {**report, "correctness_checks": correctness}
            )
        if report["passed"] is not True:
            raise SystemExit("Recognition checks failed; formal continuation remains gated")


if __name__ == "__main__":
    main()
