"""Measure each fixed segmentation and recognition endpoint on the same validation pages."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from kesar.artifacts.checkpoints import LAST_EPOCH
from kesar.artifacts.joint import JOINT_STAGES
from kesar.artifacts.serialization import object_mapping
from kesar.training.config import OSRScope
from kesar.training.recipes import Recipe
from tools.analysis.compare_abm import paired_samples
from tools.analysis.compare_joint import (
    comparison_metadata,
    page_counts,
    paired_deltas,
    shared_line_counts,
    validation_inputs,
)
from tools.analysis.joint_evidence import (
    JointArm,
    StageHistory,
    TrainingEvidence,
    checked_task,
    inspect_arm,
    require_equal_updates,
    require_osr_pair,
    stage_history,
)


def _history(arm: JointArm, training: TrainingEvidence) -> dict[str, StageHistory]:
    rounds = arm.rounds
    if len(rounds) < 2 or arm.identity.get("checkpoint_policy") != LAST_EPOCH:
        raise ValueError("Expected at least two rounds with fixed last-epoch checkpoints")
    history: dict[str, StageHistory] = {}
    for current in rounds:
        for stage in JOINT_STAGES:
            block = stage_history(arm, stage, training, current)
            if current.index > 1:
                require_equal_updates(history[str(rounds[0].directory / stage)], block)
            history[str(current.directory / stage)] = block
    return history


def compare_rounds(run: Path) -> dict[str, object]:
    arm = inspect_arm(run)
    rounds = arm.rounds
    task = checked_task(arm)
    history = _history(arm, TrainingEvidence.read(task))
    pairs = ["t3_t4"]
    contrasts: list[tuple[str, str]] = []
    for current in rounds:
        incoming = pairs[-1]
        segment, refresh = current.segmentation, current.recognition
        pairs.extend((segment, refresh))
        contrasts.extend(((incoming, segment), (segment, refresh), (incoming, refresh)))

    first, final = rounds[0].recognition, rounds[-1].recognition
    contrasts.extend(((pairs[0], final), (first, final)))
    pages, source_tokens = validation_inputs(task)
    counts = {pair: page_counts(arm, pair, pages, source_tokens) for pair in pairs}
    samples = paired_samples(len(pages))
    config = object_mapping(arm.identity["config"], "joint config")
    return {
        "schema": "paired-joint-rounds-validation-v1",
        "primary": f"{final}_minus_{first}.cer",
        "scope": "Within-run changes include the extra training steps in later rounds.",
        "joint_rounds": len(rounds),
        "checkpoint_policy": LAST_EPOCH,
        "recipe": arm.identity["recipe"],
        "osr_scope": arm.osr_scope if arm.identity["recipe"] == Recipe.B3 else None,
        "seed": config["seed"],
        "precision": config["precision"],
        "world_size": arm.identity["world_size"],
        **comparison_metadata(task, pages, {"joint": arm}, Path(__file__)),
        "history": {key: asdict(block) for key, block in history.items()},
        "metrics": {pair: arm.replay[pair] for pair in pairs},
        "contrasts": {
            f"{right}_minus_{left}": paired_deltas(counts[left], counts[right], samples)
            for left, right in dict.fromkeys(contrasts)
        },
    }


def compare_local_osr(count_run: Path, local_run: Path) -> dict[str, object]:
    """Contrast local and line-count OSR at each matched training endpoint."""
    count = inspect_arm(count_run, Recipe.B3)
    local = inspect_arm(local_run, Recipe.B3)
    require_osr_pair(count, local, OSRScope.COUNT_MISMATCH, OSRScope.LCS_LOCAL)
    task = checked_task(count)
    training = TrainingEvidence.read(task)
    baseline = _history(count, training)
    candidate = _history(local, training)
    for key, block in baseline.items():
        require_equal_updates(block, candidate[key])
    pages, tokens = validation_inputs(task)
    samples = paired_samples(len(pages))
    arms = {"count": count, "local": local}
    final = local.rounds[-1]
    config = object_mapping(local.identity["config"], "joint config")
    return {
        "schema": "paired-local-osr-validation-v1",
        "primary": f"{final.recognition}.cer",
        "scope": "Local OSR minus count-mismatch OSR at the same round and stage.",
        "joint_rounds": final.total,
        "checkpoint_policy": LAST_EPOCH,
        "seed": config["seed"],
        "precision": config["precision"],
        "world_size": local.identity["world_size"],
        "osr_scopes": {name: arm.osr_scope for name, arm in arms.items()},
        **comparison_metadata(task, pages, arms, Path(__file__)),
        "metrics": {name: arm.replay for name, arm in arms.items()},
        "shared_lines": shared_line_counts(
            pages, {name: arm.root for name, arm in arms.items()}, final
        ),
        "contrasts": {
            pair: paired_deltas(
                page_counts(count, pair, pages, tokens),
                page_counts(local, pair, pages, tokens),
                samples,
            )
            for current in local.rounds
            for pair in (current.segmentation, current.recognition)
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--count-control", type=Path, help="Compare a local OSR run against a count-mismatch run"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = (
        compare_rounds(args.run)
        if args.count_control is None
        else compare_local_osr(args.count_control, args.run)
    )
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report + "\n")


if __name__ == "__main__":
    main()
