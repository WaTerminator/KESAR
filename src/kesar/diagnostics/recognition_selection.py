"""Compare every completed T4 epoch on the original line-only validation cohort."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import cv2
import torch

from kesar.artifacts.predictions import (
    read_predictions,
    read_raw_predictions,
    write_predictions,
    write_raw_predictions,
)
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.recognition_selection import (
    SELECTION_POLICY,
    RecognitionCandidate,
    choose_recognition_candidate,
    inspect_retained_recognition_stage,
)
from kesar.artifacts.serialization import (
    file_hash,
    number,
    object_list,
    object_mapping,
    text_value,
    write_json,
)
from kesar.artifacts.weights import (
    FrozenStage,
    inspect_completed_recognition_stage,
    read_object,
    selected_epoch,
)
from kesar.data.images import read_rgb
from kesar.diagnostics.complete_recognition import EvaluationInputs, EvaluationSplit, inspect_inputs
from kesar.diagnostics.recognition_metrics import regroup_raw_characters, summarize_text_pairs
from kesar.evaluation import evaluate_pages
from kesar.inference.bundles import ModelBundle, load_recognition_bundle
from kesar.inference.characters import predict_raw_characters
from kesar.inference.config import DecodeConfig, decode_record, read_profile
from kesar.inference.page import predict_from_scores
from kesar.inference.scores import PageScores
from kesar.inference.segmentation import segment_image
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    DistributedContext,
    distributed_session,
    load_distributed_weights,
    model_digest,
)
from kesar.types import PageCharacterPrediction, PagePrediction


def evaluate_candidate(
    inputs: EvaluationInputs,
    stage: FrozenStage,
    bundle: ModelBundle,
    maps: tuple[PageScores, ...],
    context: DistributedContext,
    decode: DecodeConfig,
    output: Path,
) -> RecognitionCandidate:
    """Keep deployment batching exact and score every raw crop separately."""
    load_distributed_weights(
        Path(stage.checkpoint), bundle.recognizer, stage.identity, epoch=stage.best_epoch
    )
    bundle.recognizer.eval().requires_grad_(False)
    before = model_digest(bundle.recognizer, context)
    predictions: list[PagePrediction] = []
    raw: list[PageCharacterPrediction] = []
    for page, scores in zip(inputs.pages, maps, strict=True):
        image = read_rgb(page.image_path)
        predictions.append(
            predict_from_scores(
                page.page_id,
                image,
                scores,
                bundle.recognizer,
                bundle.vocabulary,
                context.device,
                decode,
            )
        )
        raw.append(
            predict_raw_characters(
                page.page_id,
                image,
                scores,
                bundle.recognizer,
                bundle.vocabulary,
                context.device,
                decode,
            )
        )
    if model_digest(bundle.recognizer, context) != before:
        raise RuntimeError(f"Recognition checkpoint changed during selection: {stage.checkpoint}")
    output.mkdir(parents=True, exist_ok=False)
    write_predictions(output / "predictions.jsonl", tuple(predictions))
    write_raw_predictions(output / "raw_characters.jsonl", tuple(raw))
    deployed = read_predictions(output / "predictions.jsonl")
    raw_replay = read_raw_predictions(output / "raw_characters.jsonl")
    if deployed != tuple(predictions) or raw_replay != tuple(raw):
        raise RuntimeError("Selection prediction serialization changed outputs")
    history = object_list(
        read_object(inputs.run / "T4_recognition/progress.json")["history"], "T4 history"
    )
    expected_cer = -number(
        object_mapping(history[stage.best_epoch - 1], "epoch record")["validation_score"],
        "recorded CER",
    )
    complete = evaluate_pages(inputs.pages, deployed, 0.5)
    if complete["cer"] != expected_cer:
        raise RuntimeError(f"Epoch {stage.best_epoch} CER does not replay its training record")
    delivered = selected_epoch(read_object(inputs.run / "T4_recognition/artifact.json"))
    if stage.best_epoch == delivered and deployed != inputs.expected_predictions:
        raise RuntimeError(
            "The original selected checkpoint does not replay its independent delivery"
        )
    pairs = tuple(
        pair
        for page, prediction in zip(inputs.pages, raw_replay, strict=True)
        for pair in regroup_raw_characters(page, prediction)
    )
    conditional = summarize_text_pairs(pairs)
    write_json(
        output / "metrics.json",
        {
            "epoch": stage.best_epoch,
            "checkpoint_sha256": stage.checkpoint_sha256,
            "model_sha256": before,
            "complete_page": complete,
            "conditional_all_raw_candidates": asdict(conditional),
            "deployment_training_cer_exact": True,
            "original_delivery_replay_exact": stage.best_epoch == delivered,
        },
    )
    return RecognitionCandidate(
        stage.best_epoch,
        stage.checkpoint_sha256,
        number(complete["f1"], "F1"),
        number(complete["cer"], "CER"),
        number(conditional.one_minus_ned, "conditional 1-NED"),
    )


def select_recognition_checkpoints(
    inputs: EvaluationInputs,
    decode: DecodeConfig,
    minimum_line_f1: float,
    output: Path,
    device: torch.device,
) -> None:
    """Freeze all completed epochs before scoring; never inspect a test cohort."""
    if inputs.split != EvaluationSplit.VALIDATION or not 0 <= minimum_line_f1 <= 1:
        raise ValueError("Recognition selection requires validation and an F1 floor in [0, 1]")
    if (
        inputs.expected_validation_metrics is None
        or number(inputs.expected_validation_metrics["f1"], "frozen line F1") <= minimum_line_f1
    ):
        raise ValueError("Frozen SKE line F1 does not strictly exceed the selection floor")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    code_hash = source_digest()
    parent = inspect_completed_recognition_stage(inputs.run, inputs.task)
    stages = tuple(
        inspect_retained_recognition_stage(inputs.run, parent, epoch)
        for epoch in range(1, parent.completed_epochs + 1)
    )
    files = {
        **inputs.file_sha256,
        **{stage.checkpoint: stage.checkpoint_sha256 for stage in stages},
    }
    plan: dict[str, object] = {
        "schema": "recognition-checkpoint-selection-v1",
        "policy": SELECTION_POLICY,
        "run": str(inputs.run),
        "task": str(inputs.task),
        "parent_stage": asdict(parent),
        "parent_run_sha256": file_hash(inputs.run / "run.json"),
        "source_sha256": code_hash,
        "training_source_sha256": inputs.training_source_sha256,
        "validation_split": "val",
        "character_truth_used_for_selection": False,
        "decode": decode_record(decode),
        "minimum_line_f1": minimum_line_f1,
        "epochs": [stage.best_epoch for stage in stages],
        "pages": [page.page_id for page in inputs.pages],
        "input_sha256": files,
    }
    write_json(output / "plan.json", plan)
    configure_runtime()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    candidates: list[RecognitionCandidate] = []
    with distributed_session(device) as context:
        if context.world_size != 1:
            raise ValueError("Checkpoint selection uses one process; do not launch with torchrun")
        bundle = load_recognition_bundle(inputs.run, context.device)
        segmenter_digest = model_digest(bundle.segmenter, context)
        cached: list[PageScores] = []
        for page in inputs.pages:
            if file_hash(Path(page.image_path)) != page.image_sha256:
                raise ValueError(f"Validation image changed: {page.image_path}")
            files[page.image_path] = page.image_sha256
            scores = segment_image(
                read_rgb(page.image_path), bundle.segmenter, context.device, decode.short_side
            )
            scores.native.setflags(write=False)
            cached.append(scores)
        maps = tuple(cached)
        for stage in stages:
            directory = output / f"epoch-{stage.best_epoch:04d}"
            candidate = evaluate_candidate(inputs, stage, bundle, maps, context, decode, directory)
            candidates.append(candidate)
            for name in ("predictions.jsonl", "raw_characters.jsonl", "metrics.json"):
                path = directory / name
                files[str(path)] = file_hash(path)
            if source_digest() != code_hash:
                raise RuntimeError("Selection implementation changed during evaluation")
            print(
                json.dumps({"event": "recognition_checkpoint_evaluated", **asdict(candidate)}),
                flush=True,
            )
        if model_digest(bundle.segmenter, context) != segmenter_digest:
            raise RuntimeError("Frozen SKE model changed during recognition selection")
    if len({candidate.line_f1 for candidate in candidates}) != 1:
        raise RuntimeError("Recognition-only selection changed line-detection quality")
    selected = choose_recognition_candidate(tuple(candidates), minimum_line_f1)
    for filename, digest in files.items():
        if file_hash(Path(filename)) != digest:
            raise RuntimeError(f"Selection input or prediction changed: {filename}")
    if source_digest() != code_hash:
        raise RuntimeError("Selection implementation changed before finalization")
    files[str(output / "plan.json")] = file_hash(output / "plan.json")
    write_json(
        output / "selection.json",
        {
            **plan,
            "passed": True,
            "input_sha256": files,
            "selected_epoch": selected.epoch,
            "candidates": [asdict(candidate) for candidate in candidates],
            "independent_selected_audit_required": True,
            "scope": "All completed epochs, original validation cohort and frozen decode profile. Primary score is macro 1-NED over all raw character candidates grouped by reference lines, retaining empty lines and raw Unicode. Every epoch reproduces its training CER; the original selected epoch reproduces every saved deployment prediction. Historical progress and best-epoch artifacts are unchanged. Independent selected-checkpoint audit remains required before use; no test or character-truth selection, no training resume.",
        },
    )
    print(json.dumps({"event": "recognition_checkpoint_selected", **asdict(selected)}), flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--minimum-line-f1", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    identity = object_mapping(
        read_object(args.run / "run.json")["identity"], "recognition identity"
    )
    task = Path(text_value(identity["task"], "recognition task"))
    decode = read_profile(args.profile, task.name).decode
    inputs = inspect_inputs(args.run, EvaluationSplit.VALIDATION, decode)
    select_recognition_checkpoints(
        inputs, decode, args.minimum_line_f1, args.output, torch.device(args.device)
    )


if __name__ == "__main__":
    main()
