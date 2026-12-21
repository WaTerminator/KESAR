"""Independently audit completed OCR and recognition over all raw character candidates."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter

import cv2
import torch

from kesar.artifacts.predictions import (
    read_predictions,
    read_raw_predictions,
    write_predictions,
    write_raw_predictions,
)
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.recognition_selection import inspect_recognition_selection
from kesar.artifacts.serialization import file_hash, object_mapping, text_value, write_json
from kesar.artifacts.weights import inspect_completed_recognition_stage, read_object
from kesar.data.images import read_rgb
from kesar.data.manifests import read_pages
from kesar.diagnostics.recognition_metrics import (
    audit_predictions,
    regroup_raw_characters,
    summarize_text_pairs,
)
from kesar.inference.bundles import load_recognition_bundle, load_selected_recognition_bundle
from kesar.inference.characters import predict_raw_characters
from kesar.inference.config import DecodeConfig, decode_record, read_profile
from kesar.inference.page import predict_from_scores
from kesar.inference.segmentation import segment_image
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import distributed_session, model_digest
from kesar.types import PageCharacterPrediction, PagePrediction, PageRecord


class EvaluationSplit(StrEnum):
    VALIDATION = "val"
    TEST = "test"


@dataclass(frozen=True)
class EvaluationInputs:
    run: Path
    task: Path
    split: EvaluationSplit
    pages: tuple[PageRecord, ...]
    expected_predictions: tuple[PagePrediction, ...] | None
    expected_raw_predictions: tuple[PageCharacterPrediction, ...] | None
    expected_validation_metrics: dict[str, object] | None
    expected_conditional_metrics: dict[str, object] | None
    selection: Path | None
    training_source_sha256: str
    file_sha256: dict[str, str]


def inspect_inputs(
    run: Path, split: EvaluationSplit, decode: DecodeConfig, selection: Path | None = None
) -> EvaluationInputs:
    run = run.resolve()
    identity = object_mapping(read_object(run / "run.json")["identity"], "recognition identity")
    task = Path(text_value(identity["task"], "recognition task")).resolve()
    stage = inspect_completed_recognition_stage(run, task)
    selected = (
        inspect_recognition_selection(run, task, selection) if selection is not None else None
    )
    if selected is not None:
        stage = selected.stage
    if identity["decode"] != decode_record(decode):
        raise ValueError("Complete recognition audit requires the run's frozen inference profile")
    configuration = object_mapping(identity["config"], "recognition configuration")
    limits = object_mapping(configuration["page_limits"], "recognition page limits")
    if split == EvaluationSplit.TEST and any(value is not None for value in limits.values()):
        raise ValueError("Test evaluation requires a completed full-data training run")
    if split == EvaluationSplit.TEST and selected is not None:
        delivery = read_object(selected.evidence.parent / "delivery/report.json")
        if (
            delivery.get("passed") is not True
            or delivery.get("split") != EvaluationSplit.VALIDATION.value
            or delivery.get("checkpoint_selection_sha256") != selected.evidence_sha256
            or delivery.get("deployment_replay_exact") is not True
            or delivery.get("raw_selection_replay_exact") is not True
        ):
            raise ValueError(
                "Selected-checkpoint test requires its independent validation delivery"
            )
    manifest = task / f"target_{split.value}.jsonl"
    pages = read_pages(manifest)
    expected: tuple[PagePrediction, ...] | None = None
    expected_raw: tuple[PageCharacterPrediction, ...] | None = None
    expected_metrics: dict[str, object] | None = None
    if split == EvaluationSplit.VALIDATION:
        limit = limits["validation"]
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"Invalid validation page limit: {limit!r}")
        pages = pages[:limit]
        expected = read_predictions(
            selected.predictions if selected is not None else run / "validation_predictions.jsonl"
        )
        expected_metrics = (
            selected.validation
            if selected is not None
            else object_mapping(
                read_object(run / "verification.json")["validation"], "training validation"
            )
        )
        if selected is not None:
            expected_raw = read_raw_predictions(
                selected.predictions.with_name("raw_characters.jsonl")
            )
        if tuple(page.page_id for page in pages) != tuple(page.page_id for page in expected):
            raise ValueError("Saved predictions do not exactly cover the run's validation pages")
    if not pages or any(not page.annotated or page.characters for page in pages):
        raise ValueError(
            f"Evaluation requires nonempty, line-annotated pages without character truth: {manifest}"
        )
    paths = (
        run / "run.json",
        run / "verification.json",
        run / "delivery/verification.json",
        run / "validation_predictions.jsonl",
        run / "vocabulary.json",
        run / "pretrained/T3_structure.pt",
        run / "T4_recognition/artifact.json",
        run / "T4_recognition/progress.json",
        Path(stage.checkpoint),
        *sorted(task.glob("*.json*")),
    )
    files = {str(path): file_hash(path) for path in paths}
    if selected is not None:
        files.update(selected.file_sha256)
    return EvaluationInputs(
        run,
        task,
        split,
        pages,
        expected,
        expected_raw,
        expected_metrics,
        selected.conditional_validation
        if selected is not None and split == EvaluationSplit.VALIDATION
        else None,
        selected.evidence if selected is not None else None,
        text_value(identity["source_sha256"], "training source"),
        files,
    )


def evaluate_complete(
    inputs: EvaluationInputs, decode: DecodeConfig, output: Path, device: torch.device
) -> None:
    """Replay deployment batches and separately evaluate unfiltered raw crops.

    Reference lines are consumed only after image-only predictions are saved.
    Empty lines remain in the main conditional metric. Existing outputs are
    never overwritten, and historical training/delivery artifacts stay intact.
    """
    started = perf_counter()
    code_hash = source_digest()
    configure_runtime()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "inputs.json",
        {
            "run": str(inputs.run),
            "task": str(inputs.task),
            "split": inputs.split.value,
            "source_sha256": code_hash,
            "training_source_sha256": inputs.training_source_sha256,
            "file_sha256": inputs.file_sha256,
            "decode": decode_record(decode),
            "checkpoint_selection": str(inputs.selection) if inputs.selection is not None else None,
            "pages": [page.page_id for page in inputs.pages],
        },
    )
    predictions: list[PagePrediction] = []
    raw: list[PageCharacterPrediction] = []
    with distributed_session(device) as context:
        if context.world_size != 1:
            raise ValueError("This independent audit uses one process; do not launch with torchrun")
        bundle = (
            load_recognition_bundle(inputs.run, context.device)
            if inputs.selection is None
            else load_selected_recognition_bundle(inputs.run, inputs.selection, context.device)
        )
        bundle.recognizer.requires_grad_(False)
        initial = (
            model_digest(bundle.segmenter, context),
            model_digest(bundle.recognizer, context),
        )
        for index, page in enumerate(inputs.pages):
            if file_hash(Path(page.image_path)) != page.image_sha256:
                raise ValueError(f"Evaluation image changed after preparation: {page.page_id}")
            image = read_rgb(page.image_path)
            scores = segment_image(image, bundle.segmenter, context.device, decode.short_side)
            prediction = predict_from_scores(
                page.page_id,
                image,
                scores,
                bundle.recognizer,
                bundle.vocabulary,
                context.device,
                decode,
            )
            if (
                inputs.expected_predictions is not None
                and prediction != inputs.expected_predictions[index]
            ):
                raise ValueError(
                    f"Fresh deployment prediction differs from delivery: {page.page_id}"
                )
            predictions.append(prediction)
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
            if (index + 1) % 20 == 0 or index + 1 == len(inputs.pages):
                print(
                    json.dumps(
                        {
                            "event": "complete_recognition_audit",
                            "pages": index + 1,
                            "total": len(inputs.pages),
                        }
                    ),
                    flush=True,
                )
        if initial != (
            model_digest(bundle.segmenter, context),
            model_digest(bundle.recognizer, context),
        ):
            raise RuntimeError("A frozen model changed during independent recognition evaluation")
    write_predictions(output / "predictions.jsonl", tuple(predictions))
    write_raw_predictions(output / "raw_characters.jsonl", tuple(raw))
    replay = read_predictions(output / "predictions.jsonl")
    raw_replay = read_raw_predictions(output / "raw_characters.jsonl")
    if replay != tuple(predictions) or raw_replay != tuple(raw):
        raise RuntimeError("Saved evaluation predictions differ from their in-memory values")
    if (
        inputs.expected_raw_predictions is not None
        and raw_replay != inputs.expected_raw_predictions
    ):
        raise ValueError("Fresh raw-character predictions differ from checkpoint selection")
    metrics = audit_predictions(inputs.pages, replay)
    if (
        inputs.expected_validation_metrics is not None
        and metrics["complete_page"] != inputs.expected_validation_metrics
    ):
        raise ValueError("Fresh validation metrics differ from the completed training run")
    pairs = tuple(
        pair
        for page, prediction in zip(inputs.pages, raw_replay)
        for pair in regroup_raw_characters(page, prediction)
    )
    conditional = asdict(summarize_text_pairs(pairs))
    if (
        inputs.expected_conditional_metrics is not None
        and conditional != inputs.expected_conditional_metrics
    ):
        raise ValueError("Fresh conditional metrics differ from checkpoint selection")
    for filename, expected_hash in inputs.file_sha256.items():
        if file_hash(Path(filename)) != expected_hash:
            raise RuntimeError(f"Evaluation input changed during the audit: {filename}")
    if source_digest() != code_hash:
        raise RuntimeError("Evaluation source changed during the audit")
    write_json(
        output / "report.json",
        {
            "schema": "complete-recognition-evaluation-v1",
            "passed": True,
            "source_sha256": code_hash,
            "training_source_sha256": inputs.training_source_sha256,
            "split": inputs.split.value,
            "task": inputs.task.name,
            "models_unchanged": True,
            "inputs_unchanged": True,
            "deployment_replay_exact": inputs.expected_predictions is not None,
            "raw_selection_replay_exact": inputs.expected_raw_predictions is not None,
            "checkpoint_selection_sha256": (
                file_hash(inputs.selection) if inputs.selection is not None else None
            ),
            "predictions_sha256": file_hash(output / "predictions.jsonl"),
            "raw_characters_sha256": file_hash(output / "raw_characters.jsonl"),
            "input_evidence_sha256": file_hash(output / "inputs.json"),
            "raw_candidate_count": sum(len(page.characters) for page in raw_replay),
            "retained_candidate_count": sum(
                len(line.boxes) for page in replay for line in page.lines
            ),
            "metrics": metrics,
            "conditional_all_raw_candidates": conditional,
            "conditional_nonempty_only": asdict(
                summarize_text_pairs(tuple(pair for pair in pairs if pair.prediction))
            ),
            "scope": "Raw Unicode; reference line geometry is used only for conditional recognition metrics. All reference lines, including empty predictions, remain in the main denominator. Deployment metrics use original per-line recognition batches; raw-candidate recognition uses page batches. No target character annotations are consumed. A validation comparison does not establish paper-test equivalence.",
            "elapsed_seconds": perf_counter() - started,
        },
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Verified separate T4 validation selection")
    parser.add_argument(
        "--split", type=EvaluationSplit, choices=tuple(EvaluationSplit), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    identity = object_mapping(
        read_object(args.run / "run.json")["identity"], "recognition identity"
    )
    task = Path(text_value(identity["task"], "recognition task"))
    decode = read_profile(args.profile, task.name).decode
    inputs = inspect_inputs(args.run, args.split, decode, args.selection)
    evaluate_complete(inputs, decode, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
