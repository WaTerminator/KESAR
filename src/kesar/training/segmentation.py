"""Train and independently evaluate the B1 T1/T3 segmentation workflow."""

import json
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import cast

import torch

from kesar.artifacts.checkpoints import LAST_EPOCH, STAGE_SCHEMA, checkpoint_name
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, number, object_mapping, text_value, write_json
from kesar.artifacts.weights import (
    SEGMENTATION_SCHEMA,
    inspect_segmentation_stages,
    read_object,
    stage_artifacts,
)
from kesar.data.augmentation import SegmentationAugmentation
from kesar.data.datasets import source_records, target_records
from kesar.data.manifests import read_pages, require_target_lines
from kesar.data.quadrilateral_records import submitted_source_records
from kesar.data.tasks import training_data_identity
from kesar.evaluation import detection_metrics
from kesar.inference.config import INITIAL_DECODE, DecodeConfig, decode_from_record, decode_record
from kesar.inference.distributed import detection_predictions
from kesar.inference.structure_regions import StructureProcedure
from kesar.models.initialization import Initialization
from kesar.models.segmentation import Segmenter
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    DistributedContext,
    load_distributed_weights,
    model_digest,
    synchronize,
)
from kesar.training.config import ReferenceConfig, StageBudget, parse_reference_config
from kesar.training.engine import (
    EpochInput,
    best_validation_score,
    read_stage_progress,
    train_distributed_stage,
)
from kesar.training.inputs import (
    initialize_run,
    load_training_inputs,
    training_pages,
    verify_images,
)
from kesar.training.recipes import active_stages, teacher_plan
from kesar.training.stages import (
    configuration_digest,
    segmentation_epoch_input,
    stage_identity,
)
from kesar.training.teacher import distributed_pseudo_snapshot

PAPER_SKE_F1 = {"mth": 0.931, "gbachd": 0.935}


def entrypoint_digest() -> str:
    """Hash the workflow implementation, independently of its CLI wrapper."""
    return file_hash(Path(__file__))


def run_identity(
    task: Path,
    config: ReferenceConfig,
    world_size: int,
    *,
    decode: DecodeConfig = INITIAL_DECODE,
    validate_every: int = 1,
    device_type: str = "cuda",
) -> dict[str, object]:
    config.validate_device(device_type)
    if task.resolve().name != config.task:
        raise ValueError("Task manifest directory and segmentation configuration name differ")
    return {
        "schema": SEGMENTATION_SCHEMA,
        "stage_schema": STAGE_SCHEMA,
        "checkpoint_policy": LAST_EPOCH,
        "decode": decode_record(decode),
        "validate_every": validate_every,
        "device_type": device_type,
        "task": str(task.resolve()),
        "config": asdict(config),
        "recipe": "B1",
        "active_stages": active_stages(
            config, world_size, {"segmentation": None, "structure": "ske"}
        ),
        "source_sha256": source_digest(),
        "world_size": world_size,
        "entrypoint_sha256": entrypoint_digest(),
        **training_data_identity(task),
    }


def structure_budget(config: ReferenceConfig, stop: int | None, validate_every: int) -> StageBudget:
    horizon = config.structure.epochs
    budget = StageBudget(horizon if stop is None else stop, validate_every)
    if budget.stop_after_epoch > horizon:
        raise ValueError(f"T3 execution ceiling exceeds its schedule of {horizon} epochs")
    return budget


def run_segmentation(
    task: Path,
    output: Path,
    config: ReferenceConfig,
    context: DistributedContext,
    decode: DecodeConfig,
    budget: StageBudget,
) -> dict[str, object]:
    if (output / "delivery/verification.json").exists():
        raise ValueError(f"Already delivered segmentation weights cannot be overwritten: {output}")
    read_stage_progress(output / "T3_structure", budget)
    identity = run_identity(
        task,
        config,
        context.world_size,
        decode=decode,
        validate_every=budget.validate_every,
        device_type=context.device.type,
    )
    started = perf_counter()
    configure_runtime()
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    data = training_pages(
        load_training_inputs(task, output, identity), config.page_limits, context, "segmentation"
    )
    source_train, source_val = data.source_train, data.source_val
    target_train, target_val = data.target_train, data.target_val
    vocabulary = data.vocabulary
    code_hash = cast(str, identity["source_sha256"])
    data_hash = configuration_digest(
        {"files": identity["data_files"], "page_limits": asdict(config.page_limits)}
    )
    if context.primary:
        initialize_run(task, output, identity)
    synchronize(context)
    if not context.primary:
        synchronize(context)
    segmenter = Segmenter(config.initialization).to(context.device)
    if context.primary:
        synchronize(context)
    sources = source_records(source_train, SegmentationAugmentation.SOURCE_PRETRAINING)
    adaptation_sources = (
        submitted_source_records(source_train)
        if config.ske_procedure == StructureProcedure.RECTIFIED_QUADS
        else source_records(source_train, SegmentationAugmentation.SOURCE_ADAPTATION)
    )

    def source_detection() -> float:
        return number(
            detection_metrics(
                source_val, detection_predictions(source_val, segmenter, context, decode)
            )["f1"],
            "source F1",
        )

    def target_detection() -> float:
        return number(
            detection_metrics(
                target_val, detection_predictions(target_val, segmenter, context, decode)
            )["f1"],
            "target F1",
        )

    def supervised_epoch(epoch: int) -> EpochInput:
        return segmentation_epoch_input(
            sources, config.segmentation, config.patch_size, config.seed + epoch, len(sources)
        )

    def structure_epoch(epoch: int) -> EpochInput:
        pseudo = distributed_pseudo_snapshot(
            target_train,
            teacher_plan("ske", config),
            segmenter,
            None,
            vocabulary,
            context,
            epoch + 1,
            output / "pseudo/T3" / f"epoch-{epoch + 1:04d}",
            config.pseudo_workers,
            decode,
        )
        return segmentation_epoch_input(
            adaptation_sources + target_records(target_train, pseudo),
            config.structure,
            config.patch_size,
            config.seed + epoch,
            len(adaptation_sources),
        )

    supervised = train_distributed_stage(
        segmenter,
        config.segmentation,
        context,
        config.precision,
        stage_identity(
            "resnet50_unetpp",
            config.segmentation,
            config,
            vocabulary,
            data_hash,
            code_hash,
            (),
            "source",
            decode,
        ),
        output / "T1_segmentation",
        config.workers,
        config.seed,
        supervised_epoch,
        source_detection,
        "line_f1",
        0.0,
    )
    initial_metrics = detection_metrics(
        target_val, detection_predictions(target_val, segmenter, context, decode)
    )
    if context.primary:
        write_json(output / "pretrained_target_detection.json", initial_metrics)
    structure_identity = stage_identity(
        "resnet50_unetpp",
        config.structure,
        config,
        vocabulary,
        data_hash,
        code_hash,
        (model_digest(segmenter, context),),
        "ske",
        decode,
    )
    history = train_distributed_stage(
        segmenter,
        config.structure,
        context,
        config.precision,
        structure_identity,
        output / "T3_structure",
        config.workers,
        config.seed,
        structure_epoch,
        target_detection,
        "line_f1",
        0.0,
        budget,
    )
    predictions = detection_predictions(target_val, segmenter, context, decode)
    metrics = detection_metrics(target_val, predictions)
    artifact = json.loads((output / "T3_structure/artifact.json").read_text())
    load_distributed_weights(
        output / "T3_structure" / checkpoint_name(history[-1].epoch),
        segmenter,
        structure_identity,
        epoch=history[-1].epoch,
    )
    replay = detection_predictions(target_val, segmenter, context, decode)
    snapshots = [
        json.loads((output / "pseudo/T3" / f"epoch-{epoch:04d}" / "artifact.json").read_text())
        for epoch in range(1, budget.stop_after_epoch + 1)
    ]
    checks = {
        "source_loss_decreased": supervised[-1].loss < supervised[0].loss,
        "source_detection_learned": best_validation_score(supervised) > 0.05,
        "all_structure_epochs_have_supervision": all(
            record["statuses"].get("accepted", 0) > 0 for record in snapshots
        ),
        "structure_budget_complete": len(history) == budget.stop_after_epoch,
        "selected_validation_reproduced": metrics["f1"] == history[-1].validation_score,
        "validation_has_predictions": cast(int, metrics["predicted_lines"]) > 0,
        "saved_model_predictions_exact": predictions == replay,
        "no_recognition_or_joint_stages": not any(
            (output / name).exists()
            for name in ("T2_recognition", "T4_abm", "T5_osr", "T6_recognition")
        ),
    }
    if source_digest() != code_hash or file_hash(Path(__file__)) != identity["entrypoint_sha256"]:
        raise RuntimeError("Source or segmentation entrypoint changed during training")
    report: dict[str, object] = {
        "stage_artifacts": stage_artifacts(output, ("T1_segmentation", "T3_structure")),
        "passed": all(checks.values()),
        "checks": checks,
        "recipe": "B1",
        "source_sha256": code_hash,
        "run_identity": identity,
        "execution": asdict(budget),
        "validation_epochs": [row.epoch for row in history if row.validation_score is not None],
        "best_epoch": artifact["best_epoch"],
        "selected_epoch": history[-1].epoch,
        "progress_sha256": file_hash(output / "T3_structure/progress.json"),
        "artifact_sha256": file_hash(output / "T3_structure/artifact.json"),
        "pretrained_target_validation": initial_metrics,
        "validation": metrics,
        "paper_reference_f1": PAPER_SKE_F1.get(config.task),
        "comparison_scope": "Prepared target validation split. Scores depend on the corpus and split.",
        "quality_review_required_before_recognition": True,
        "session_elapsed_seconds": perf_counter() - started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    if context.primary:
        with (output / "validation_predictions.jsonl").open("w") as stream:
            for prediction in predictions:
                stream.write(json.dumps(asdict(prediction), ensure_ascii=False) + "\n")
        report["predictions_sha256"] = file_hash(output / "validation_predictions.jsonl")
        write_json(output / "verification.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    synchronize(context)
    return report


def evaluate_saved(run: Path, output: Path, context: DistributedContext) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new segmentation delivery directory: {output}")
    configure_runtime()
    run = run.resolve()
    report = read_object(run / "verification.json")
    identity = object_mapping(read_object(run / "run.json")["identity"], "segmentation identity")
    if (
        identity.get("schema") != SEGMENTATION_SCHEMA
        or identity.get("source_sha256") != source_digest()
    ):
        raise ValueError(
            "Delivery requires the original workflow version. Use segment baseline for a verified historical run."
        )
    task = Path(text_value(identity["task"], "task"))
    config = parse_reference_config(
        object_mapping(identity["config"], "segmentation configuration")
    )
    decode = decode_from_record(object_mapping(identity["decode"], "decode"), str(run))
    execution = object_mapping(report.get("execution"), "T3 budget")
    cadence = execution.get("validate_every")
    if type(cadence) is not int or cadence < 1:
        raise ValueError(f"Invalid T3 validation cadence: {run}")
    expected_identity = run_identity(
        task,
        config,
        context.world_size,
        decode=decode,
        validate_every=cadence,
        device_type=context.device.type,
    )
    if (
        report.get("passed") is not True
        or report.get("run_identity") != identity
        or identity != expected_identity
        or report.get("source_sha256") != source_digest()
        or file_hash(run / "vocabulary.json") != file_hash(task / "vocabulary.json")
    ):
        raise ValueError(
            "Independent segmentation delivery requires the recorded source, data and runtime"
        )
    t1, t3 = inspect_segmentation_stages(run, identity, report)
    pages = read_pages(task / "target_val.jsonl")[: config.page_limits.validation]
    require_target_lines(pages, "val")
    verify_images(pages, context)
    model = Segmenter(Initialization.RANDOM).to(context.device)
    load_distributed_weights(Path(t3.checkpoint), model, t3.identity, epoch=t3.best_epoch)
    predictions = detection_predictions(pages, model, context, decode)
    metrics = detection_metrics(pages, predictions)
    expected = [
        json.loads(line) for line in (run / "validation_predictions.jsonl").read_text().splitlines()
    ]
    actual = [
        json.loads(json.dumps(asdict(prediction), ensure_ascii=False)) for prediction in predictions
    ]
    if actual != expected or metrics != report["validation"]:
        raise ValueError("Independent segmentation inference differs from training-time validation")
    if context.primary:
        output.mkdir(parents=True, exist_ok=False)
        write_json(
            output / "verification.json",
            {
                "passed": True,
                "schema": SEGMENTATION_SCHEMA,
                "t1": asdict(t1),
                "t3": asdict(t3),
                "execution": execution,
                "decode": decode_record(decode),
                "source_sha256": source_digest(),
                "entrypoint_sha256": entrypoint_digest(),
                "run_verification_sha256": file_hash(run / "verification.json"),
                "predictions_exact": True,
                "metrics_exact": True,
                "validation": metrics,
            },
        )
    synchronize(context)
