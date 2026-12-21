"""Export selected T3 baselines and independently verify T1/T3 for T4."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import torch

from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, text_value, write_json
from kesar.artifacts.weights import FrozenStage, SegmentationWeights, read_object
from kesar.data.images import read_rgb
from kesar.data.manifests import read_pages, require_target_lines
from kesar.evaluation import detection_metrics
from kesar.inference.config import DecodeConfig, decode_record
from kesar.inference.distributed import (
    detection_prediction,
    ordered_predictions,
)
from kesar.inference.segmentation import segment_image
from kesar.models.initialization import Initialization
from kesar.models.segmentation import Segmenter
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    DistributedContext,
    gather_objects,
    load_distributed_weights,
    model_digest,
    shard_indices,
    synchronize,
)
from kesar.types import PagePrediction, PageRecord


@dataclass(frozen=True)
class Replay:
    model_sha256: str
    predictions: tuple[PagePrediction, ...]
    page_map_sha256: dict[str, str]


def _require_new_output(output: Path, *inputs: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if any(output.resolve().is_relative_to(path.resolve()) for path in inputs):
        raise ValueError(f"Write derived evidence outside its input directories: {output}")


def _validation_pages(task: Path, source: SegmentationWeights) -> tuple[PageRecord, ...]:
    manifest = task / "target_val.jsonl"
    if (
        source.task != str(task.resolve())
        or file_hash(manifest) != source.data_files[manifest.name]
    ):
        raise ValueError(f"Selected T3 and target validation manifest differ: {manifest}")
    pages = read_pages(manifest)
    require_target_lines(pages, "val")
    return pages


def _replay(
    pages: tuple[PageRecord, ...],
    stage: FrozenStage,
    decode: DecodeConfig,
    context: DistributedContext,
) -> Replay:
    """Start from freshly loaded weights. Retain one digest per native map."""
    checkpoint = Path(stage.checkpoint)
    if file_hash(checkpoint) != stage.checkpoint_sha256:
        raise ValueError(f"Selected {stage.stage} checkpoint changed: {checkpoint}")
    model = Segmenter(Initialization.RANDOM).to(context.device)
    load_distributed_weights(checkpoint, model, stage.identity, epoch=stage.best_epoch)
    before = model_digest(model, context)
    local: list[PagePrediction] = []
    hashes: dict[str, str] = {}
    for index in shard_indices(len(pages), context):
        page = pages[index]
        if file_hash(Path(page.image_path)) != page.image_sha256:
            raise ValueError(f"Validation image changed: {page.image_path}")
        scores = segment_image(read_rgb(page.image_path), model, context.device, decode.short_side)
        native = scores.native
        digest = sha256(str((native.shape, native.dtype, scores.pixels_per_score)).encode())
        digest.update(native.tobytes())
        hashes[page.page_id] = digest.hexdigest()
        local.append(detection_prediction(page.page_id, scores, decode))
    predictions = ordered_predictions(pages, tuple(local), context)
    by_page = {
        key: value for shard in gather_objects(hashes, context) for key, value in shard.items()
    }
    if model_digest(model, context) != before:
        raise ValueError(f"{stage.stage} model state changed during validation")
    return Replay(before, predictions, {page.page_id: by_page[page.page_id] for page in pages})


def _checked_replay(
    pages: tuple[PageRecord, ...],
    stage: FrozenStage,
    decode: DecodeConfig,
    context: DistributedContext,
) -> Replay:
    first = _replay(pages, stage, decode, context)
    if first != _replay(pages, stage, decode, context):
        raise ValueError(f"Fresh {stage.stage} reload changed weights, native maps or predictions")
    return first


def _baseline_identity(
    source: SegmentationWeights,
    decode: DecodeConfig,
    pages: tuple[PageRecord, ...],
    device_type: str,
    world_size: int,
) -> dict[str, object]:
    return {
        "schema": "segmentation-baseline-v1",
        "task": source.task,
        "segmentation_source": asdict(source),
        "training_source_sha256": source.training_source_sha256,
        "baseline_source_sha256": source_digest(),
        "checkpoint_sha256": source.t3.checkpoint_sha256,
        "target_val_sha256": source.data_files["target_val.jsonl"],
        "page_ids": [page.page_id for page in pages],
        "decode_config": decode_record(decode),
        "device_type": device_type,
        "world_size": world_size,
        "torch": str(torch.__version__),
    }


def _read_baseline(baseline: Path, expected: dict[str, object]) -> dict[str, object]:
    report = read_object(baseline / "report.json")
    if (
        any(report.get(key) != value for key, value in expected.items())
        or report.get("model_unchanged") is not True
        or report.get("fresh_native_maps_exact") is not True
        or report.get("predictions_sha256") != file_hash(baseline / "predictions.jsonl")
        or not report.get("model_sha256")
        or not report.get("metrics")
    ):
        raise ValueError(f"Baseline does not verify this T3, task, runtime and profile: {baseline}")
    return report


def export_baseline(
    task: Path,
    source: SegmentationWeights,
    decode: DecodeConfig,
    output: Path,
    context: DistributedContext,
) -> None:
    """Publish a derived validation baseline only after two independent passes agree."""
    _require_new_output(output, task, Path(source.directory))
    configure_runtime()
    pages = _validation_pages(task, source)
    identity = _baseline_identity(source, decode, pages, context.device.type, context.world_size)
    replay = _checked_replay(pages, source.t3, decode, context)
    if source_digest() != identity["baseline_source_sha256"]:
        raise RuntimeError("Source changed during T3 baseline export")
    if context.primary:
        output.mkdir(parents=True)
        path = output / "predictions.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for item in replay.predictions:
                print(json.dumps(asdict(item), ensure_ascii=False), file=stream)
        metrics = detection_metrics(pages, replay.predictions)
        write_json(
            output / "report.json",
            {
                **identity,
                "fresh_native_maps_exact": True,
                "model_unchanged": True,
                "model_sha256": replay.model_sha256,
                "page_map_sha256": replay.page_map_sha256,
                "predictions_sha256": file_hash(path),
                "metrics": metrics,
            },
        )
        print(
            json.dumps({"selected_epoch": source.t3.best_epoch, "validation": metrics}), flush=True
        )
    synchronize(context)


def verify_reuse(
    task: Path,
    source: SegmentationWeights,
    baseline: Path,
    decode: DecodeConfig,
    output: Path,
    context: DistributedContext,
) -> None:
    _require_new_output(output, task, Path(source.directory), baseline)
    configure_runtime()
    pages = _validation_pages(task, source)
    expected = _baseline_identity(source, decode, pages, context.device.type, context.world_size)
    baseline_digest = file_hash(baseline / "report.json")
    original = _read_baseline(baseline, expected)
    prediction_file = baseline / "predictions.jsonl"
    source_manifest = task / "source_val.jsonl"
    if file_hash(source_manifest) != source.data_files[source_manifest.name]:
        raise ValueError(f"Source validation manifest changed: {source_manifest}")
    source_pages = read_pages(source_manifest)[:4]
    if not source_pages or any(page.split != "val" or not page.annotated for page in source_pages):
        raise ValueError("T1 reload requires annotated source validation pages")
    t1 = _checked_replay(source_pages, source.t1, decode, context)
    t3 = _replay(pages, source.t3, decode, context)
    actual = [json.loads(json.dumps(asdict(item))) for item in t3.predictions]
    saved = [json.loads(line) for line in prediction_file.read_text().splitlines()]
    metrics = detection_metrics(pages, t3.predictions)
    if (
        file_hash(baseline / "report.json") != baseline_digest
        or file_hash(prediction_file) != original["predictions_sha256"]
        or t3.model_sha256 != original.get("model_sha256")
        or t3.page_map_sha256 != original.get("page_map_sha256")
        or actual != saved
        or metrics != original.get("metrics")
    ):
        raise ValueError("Frozen T3 inference differs from the full-validation baseline")
    if source_digest() != expected["baseline_source_sha256"]:
        raise RuntimeError("Source changed during pretrained-weight validation")
    if context.primary:
        output.mkdir(parents=True)
        report = {
            "schema": "segmentation-reuse-v2",
            "passed": True,
            "source_sha256": expected["baseline_source_sha256"],
            "task": source.task,
            "segmentation_source": asdict(source),
            "decode": decode_record(decode),
            "world_size": context.world_size,
            "device_type": context.device.type,
            "t1_reload_predictions_exact": True,
            "t1_model_sha256": t1.model_sha256,
            "t1_source_validation": detection_metrics(source_pages, t1.predictions),
            "t3_full_predictions_exact": True,
            "t3_model_sha256": t3.model_sha256,
            "validation": metrics,
            "baseline": str(baseline.resolve()),
            "baseline_report_sha256": baseline_digest,
            "baseline_predictions_sha256": original["predictions_sha256"],
        }
        write_json(output / "verification.json", report)
        print(json.dumps({"t1_reloaded": True, "t3_validation": metrics}), flush=True)
    synchronize(context)


def require_reuse(
    path: Path,
    task: Path,
    source: SegmentationWeights,
    decode: DecodeConfig,
    world_size: int,
    *,
    device_type: str = "cuda",
) -> None:
    report = read_object(path)
    if (
        report.get("passed") is not True
        or report.get("schema") != "segmentation-reuse-v2"
        or report.get("source_sha256") != source_digest()
        or report.get("task") != str(task.resolve())
        or report.get("segmentation_source") != asdict(source)
        or report.get("decode") != decode_record(decode)
        or report.get("world_size") != world_size
        or report.get("device_type") != device_type
        or report.get("t1_reload_predictions_exact") is not True
        or report.get("t3_full_predictions_exact") is not True
    ):
        raise ValueError(
            f"Recognition requires current-source verification of these exact pretrained weights and profile: {path}"
        )
    baseline = Path(text_value(report.get("baseline"), "baseline directory"))
    if file_hash(baseline / "report.json") != report.get("baseline_report_sha256"):
        raise ValueError(f"Verified baseline changed: {baseline}")
    pages = _validation_pages(task, source)
    expected = _baseline_identity(source, decode, pages, device_type, world_size)
    original = _read_baseline(baseline, expected)
    if (
        original["predictions_sha256"] != report.get("baseline_predictions_sha256")
        or original["model_sha256"] != report.get("t3_model_sha256")
        or original["metrics"] != report.get("validation")
    ):
        raise ValueError(f"Reuse report and baseline disagree: {path}")
