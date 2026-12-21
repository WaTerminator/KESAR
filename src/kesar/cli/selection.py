"""Share explicit T3 checkpoint selection across baseline, verification and training."""

import argparse
from pathlib import Path

from kesar.artifacts.selection import (
    inspect_epoch_segmentation_source,
    inspect_selected_segmentation_source,
)
from kesar.artifacts.staged import inspect_staged_segmentation_source
from kesar.artifacts.weights import SegmentationWeights, inspect_segmentation_source


def add_segmentation_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--task", type=Path, required=True)
    command.add_argument("--segmentation-run", type=Path, required=True)
    selection = command.add_mutually_exclusive_group()
    selection.add_argument("--segmentation-epoch", type=int, help="Explicit retained T3 epoch")
    selection.add_argument(
        "--segmentation-selection", type=Path, help="Line F1 and anchor evidence"
    )
    selection.add_argument(
        "--staged-segmentation-selection",
        type=Path,
        help="Character-quality decision for a historical staged SKE run",
    )
    command.add_argument("--profile", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", default="cuda:0")


def selected_segmentation(args: argparse.Namespace) -> SegmentationWeights:
    run, task = args.segmentation_run, args.task
    if args.staged_segmentation_selection is not None:
        return inspect_staged_segmentation_source(run, task, args.staged_segmentation_selection)
    if args.segmentation_selection is not None:
        return inspect_selected_segmentation_source(run, task, args.segmentation_selection)
    if args.segmentation_epoch is not None:
        return inspect_epoch_segmentation_source(run, task, args.segmentation_epoch)
    return inspect_segmentation_source(run, task)
