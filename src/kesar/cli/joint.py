"""Alternate segmentation and recognition from a delivered B2 and replay every endpoint."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from kesar.diagnostics.joint import evaluate_joint
from kesar.runtime.distributed import distributed_session, synchronize
from kesar.training.config import read_reference_config
from kesar.training.joint import run_joint
from kesar.training.joint_parent import inspect_joint_parent, joint_identity
from kesar.training.recipes import Recipe
from kesar.training.validation import announce_plan, require_training_smoke, run_quality_checks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("smoke", "train", "evaluate"):
        command = commands.add_parser(phase)
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--output", type=Path, required=True)
        if phase == "evaluate":
            command.add_argument("--run", type=Path, required=True)
            continue
        command.add_argument("--task", type=Path, required=True)
        command.add_argument(
            "--recognition-run",
            type=Path,
            required=True,
            help="Full-data B2 with independent delivery",
        )
        command.add_argument(
            "--recipe",
            type=Recipe,
            choices=(Recipe.B2, Recipe.B3),
            required=True,
            help="B2 refreshes SKE, B3 enables OSR",
        )
        command.add_argument("--config", type=Path, required=True)
        if phase == "train":
            command.add_argument("--verified-smoke", type=Path, required=True)
    args = parser.parse_args(argv)
    with distributed_session(torch.device(args.device)) as context:
        if args.phase == "evaluate":
            report = evaluate_joint(args.run, args.output, context)
            if context.primary:
                print(json.dumps(report, indent=2))
            return
        config = read_reference_config(args.config)
        parent = inspect_joint_parent(args.recognition_run, args.task, config)
        identity = joint_identity(args.task, config, parent, args.recipe, context)
        if context.primary:
            announce_plan(identity)
        correctness: dict[str, object] = {}
        if args.phase == "train":
            require_training_smoke(args.verified_smoke, identity)
        elif context.primary:
            correctness = run_quality_checks()
        synchronize(context)
        report = run_joint(
            args.task, args.output, config, parent, args.recipe, context, identity, correctness
        )
        if report["passed"] is not True:
            raise SystemExit("Joint verification failed. Inspect the run before continuing.")
