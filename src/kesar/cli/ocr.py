"""Command-line entry points for T1-T6 training and paired-model inference."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from kesar.inference.bundles import load_inference_bundle
from kesar.inference.config import INITIAL_DECODE, read_profile
from kesar.inference.export import check_outputs, evaluate_manifest, write_predictions
from kesar.inference.portable import export_bundle, load_portable_bundle
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import distributed_session, gather_objects, synchronize
from kesar.training.config import read_reference_config
from kesar.training.pipeline import reference_identity, run_reference_training
from kesar.training.recipes import Recipe
from kesar.training.validation import announce_plan, require_training_smoke, run_quality_checks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kesar ocr")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Export an inference-only model pair on CPU")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True, help="New portable bundle directory")
    export.add_argument("--profile", type=Path, help="Set the deployment profile for this task")
    for name in ("predict", "evaluate"):
        command = commands.add_parser(name)
        models = command.add_mutually_exclusive_group(required=True)
        models.add_argument("--run", type=Path, help="Completed OCR run")
        models.add_argument("--bundle", type=Path, help="Directory created by ocr export")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cuda:0")
        command.add_argument(
            "--profile",
            type=Path,
            help="Override the run or bundle decoder with a profile for the same task",
        )
        if name == "predict":
            command.add_argument("--images", type=Path, nargs="+", required=True)
        else:
            command.add_argument("--manifest", type=Path, required=True)
    for name in ("smoke", "train"):
        command = commands.add_parser(name)
        command.add_argument("--task", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--profile", type=Path, help="Decoder and teacher scale for this task")
        command.add_argument("--device", default="cuda:0")
        command.add_argument(
            "--recipe", choices=[recipe.value for recipe in Recipe], default=Recipe.B3.value
        )
        if name == "train":
            command.add_argument("--verified-smoke", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        export_bundle(args.run, args.output, args.profile)
        return
    if args.command in ("predict", "evaluate"):
        check_outputs(args.output, args.command)
        device = torch.device(args.device)
        configure_runtime()
        if args.bundle is not None:
            bundle, decode = load_portable_bundle(args.bundle, device)
        else:
            bundle, decode = load_inference_bundle(args.run, device)
        if args.profile is not None:
            decode = read_profile(args.profile, bundle.origin.task).decode
        if args.command == "predict":
            write_predictions(tuple(args.images), bundle, device, args.output, decode)
        else:
            metrics = evaluate_manifest(args.manifest, bundle, device, args.output, decode)
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return
    reference_config = read_reference_config(args.config)
    decode = (
        read_profile(args.profile, reference_config.task).decode
        if args.profile is not None
        else INITIAL_DECODE
    )
    with distributed_session(torch.device(args.device)) as context:
        expected = reference_identity(
            args.task,
            reference_config,
            Recipe(args.recipe),
            context.world_size,
            device_type=context.device.type,
            decode=decode,
        )
        if context.primary:
            announce_plan(expected)
        correctness_reference: dict[str, object] = {}
        if args.command == "train":
            require_training_smoke(args.verified_smoke, expected)
        elif context.primary:
            correctness_reference = run_quality_checks()
        synchronize(context)
        correctness_reference = gather_objects(correctness_reference, context)[0]
        reference_report = run_reference_training(
            args.task, args.output, reference_config, context, Recipe(args.recipe), decode
        )
        if args.command == "smoke" and context.primary:
            reference_report["correctness_checks"] = correctness_reference
            (args.output / "verification.json").write_text(
                json.dumps(reference_report, ensure_ascii=False, indent=2) + "\n"
            )
        if reference_report["passed"] is not True:
            raise SystemExit("Reference end-to-end checks failed; formal training remains gated")
    return


if __name__ == "__main__":
    main()
