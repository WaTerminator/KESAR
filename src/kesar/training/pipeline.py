"""Compose the T1-T6 KESAR stages from explicit recipes and model snapshots."""

import json
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import cast

import torch

from kesar.artifacts.checkpoints import LAST_EPOCH, STAGE_SCHEMA
from kesar.artifacts.joint import joint_stage_paths, recorded_rounds
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import number
from kesar.artifacts.weights import stage_artifacts
from kesar.data.augmentation import CharacterAugmentation, SegmentationAugmentation
from kesar.data.datasets import CharacterCache, source_records, target_records
from kesar.data.images import read_rgb
from kesar.data.quadrilateral_records import submitted_source_records
from kesar.data.tasks import training_data_identity
from kesar.evaluation import evaluate_pages
from kesar.inference.bundles import load_reference_bundle
from kesar.inference.config import INITIAL_DECODE, DecodeConfig, decode_record
from kesar.inference.distributed import (
    detection_predictions,
    distributed_character_accuracy,
    ocr_predictions,
)
from kesar.inference.page import predict_page
from kesar.inference.structure_regions import StructureProcedure
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    DistributedContext,
    gather_objects,
    model_digest,
    synchronize,
)
from kesar.training.config import ReferenceConfig
from kesar.training.engine import EpochInput, best_validation_score, train_distributed_stage
from kesar.training.inputs import (
    initialize_run,
    load_training_inputs,
    training_pages,
)
from kesar.training.joint_stages import train_joint_stages
from kesar.training.recipes import Recipe, active_stages, recipe_plan, teacher_plan
from kesar.training.stages import (
    adaptation_recognition_epoch_input,
    configuration_digest,
    recognition_epoch_input,
    segmentation_epoch_input,
    shared_character_cache,
    stage_identity,
)
from kesar.training.teacher import distributed_pseudo_snapshot


def reference_identity(
    task: Path,
    config: ReferenceConfig,
    recipe: Recipe,
    world_size: int,
    *,
    device_type: str = "cuda",
    decode: DecodeConfig = INITIAL_DECODE,
) -> dict[str, object]:
    config.validate_device(device_type)
    plan = recipe_plan(recipe)
    return {
        "schema": "reference-v1",
        "stage_schema": STAGE_SCHEMA,
        "checkpoint_policy": LAST_EPOCH,
        "task": str(task.resolve()),
        "config": asdict(config),
        "recipe": recipe.value,
        "decode": decode_record(decode),
        "active_stages": active_stages(
            config,
            world_size,
            {
                "segmentation": None,
                "recognition": None,
                "structure": plan.structure_stage,
                "abductive_recognition": plan.recognition_stage,
                "joint_segmentation": plan.joint_stage,
                "refreshed_recognition": plan.recognition_stage,
            },
        ),
        "source_sha256": source_digest(),
        **training_data_identity(task),
        "world_size": world_size,
        "device_type": device_type,
    }


def run_reference_training(
    task_directory: Path,
    output: Path,
    config: ReferenceConfig,
    context: DistributedContext,
    recipe: Recipe,
    decode: DecodeConfig = INITIAL_DECODE,
) -> dict[str, object]:
    identity = reference_identity(
        task_directory,
        config,
        recipe,
        context.world_size,
        device_type=context.device.type,
        decode=decode,
    )
    plan = recipe_plan(recipe)
    if task_directory.resolve().name != config.task:
        raise ValueError("Task manifest directory and reference configuration name differ")
    started = perf_counter()
    code_hash = cast(str, identity["source_sha256"])
    configure_runtime()
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    data = training_pages(
        load_training_inputs(task_directory, output, identity),
        config.page_limits,
        context,
        "reference",
    )
    source_train, source_val = data.source_train, data.source_val
    target_train, target_val = data.target_train, data.target_val
    vocabulary = data.vocabulary
    data_hash = configuration_digest(
        {"files": identity["data_files"], "page_limits": asdict(config.page_limits)}
    )
    if context.primary:
        initialize_run(task_directory, output, identity)
    synchronize(context)
    # Let rank 0 fill the shared ImageNet download cache before other ranks load.
    if not context.primary:
        synchronize(context)
    segmenter = Segmenter(config.initialization).to(context.device)
    recognizer = Recognizer(len(vocabulary.tokens), config.initialization).to(context.device)
    if context.primary:
        synchronize(context)
    sources = source_records(source_train, SegmentationAugmentation.SOURCE_PRETRAINING)
    adaptation_sources = source_records(source_train, SegmentationAugmentation.SOURCE_ADAPTATION)
    structure_sources = (
        submitted_source_records(source_train)
        if plan.structure_stage == "ske"
        and config.ske_procedure == StructureProcedure.RECTIFIED_QUADS
        else adaptation_sources
    )
    source_cache_path = output / "cache/source_train"
    source_characters = shared_character_cache(
        source_train,
        (),
        vocabulary,
        source_cache_path,
        context,
    )
    validation_characters = shared_character_cache(
        source_val,
        (),
        vocabulary,
        output / "cache/source_val",
        context,
    )
    source_cache = CharacterCache(
        source_cache_path,
        len(source_characters.labels),
        CharacterAugmentation.SOURCE,
        source_characters.provenance_sha256,
    )
    initial_accuracy = distributed_character_accuracy(
        recognizer, validation_characters, context, 256
    )

    def source_detection() -> float:
        return number(
            evaluate_pages(
                source_val, detection_predictions(source_val, segmenter, context, decode), 0.5
            )["f1"],
            "source F1",
        )

    def target_detection() -> float:
        return number(
            evaluate_pages(
                target_val, detection_predictions(target_val, segmenter, context, decode), 0.5
            )["f1"],
            "target F1",
        )

    def source_accuracy() -> float:
        return distributed_character_accuracy(recognizer, validation_characters, context, 256)

    def complete_ocr() -> float:
        return -number(
            evaluate_pages(
                target_val,
                ocr_predictions(target_val, segmenter, recognizer, vocabulary, context, decode),
                0.5,
            )["cer"],
            "CER",
        )

    def pretraining_epoch(epoch: int) -> EpochInput:
        return segmentation_epoch_input(
            sources, config.segmentation, config.patch_size, config.seed + epoch, len(sources)
        )

    def recognition_epoch(epoch: int) -> EpochInput:
        return recognition_epoch_input((source_cache,), config.recognition, config.seed + epoch)

    s0 = train_distributed_stage(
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
        pretraining_epoch,
        source_detection,
        "line_f1",
        0.0,
    )
    r0 = train_distributed_stage(
        recognizer,
        config.recognition,
        context,
        config.precision,
        stage_identity(
            "resnet34",
            config.recognition,
            config,
            vocabulary,
            data_hash,
            code_hash,
            (),
            "source",
            decode,
        ),
        output / "T2_recognition",
        config.workers,
        config.seed,
        recognition_epoch,
        source_accuracy,
        "character_accuracy",
        0.67,
    )

    def structure_epoch(epoch: int) -> EpochInput:
        pseudo = distributed_pseudo_snapshot(
            target_train,
            teacher_plan(plan.structure_stage, config),
            segmenter,
            None,
            vocabulary,
            context,
            epoch + 1,
            output / "pseudo" / "T3" / f"epoch-{epoch + 1:04d}",
            config.pseudo_workers,
            decode,
        )
        records = structure_sources + target_records(target_train, pseudo)
        return segmentation_epoch_input(
            records,
            config.structure,
            config.patch_size,
            config.seed + epoch,
            len(structure_sources),
        )

    def matching_epoch(epoch: int) -> EpochInput:
        pseudo = distributed_pseudo_snapshot(
            target_train,
            teacher_plan(plan.recognition_stage, config),
            segmenter,
            recognizer,
            vocabulary,
            context,
            epoch + 1,
            output / "pseudo" / "T4" / f"epoch-{epoch + 1:04d}",
            config.pseudo_workers,
            decode,
        )
        path = output / "cache" / "T4" / f"epoch-{epoch + 1:04d}"
        samples = shared_character_cache(target_train, pseudo, vocabulary, path, context)
        target_cache = CharacterCache(
            path,
            len(samples.labels),
            CharacterAugmentation.PSEUDO,
            samples.provenance_sha256,
        )
        return adaptation_recognition_epoch_input(
            (source_cache, target_cache),
            config.abductive_recognition,
            config.seed + epoch,
            logit_adjustment_tau=config.recognition_logit_adjustment,
            vocabulary_size=len(vocabulary.tokens),
        )

    train_distributed_stage(
        segmenter,
        config.structure,
        context,
        config.precision,
        stage_identity(
            "resnet50_unetpp",
            config.structure,
            config,
            vocabulary,
            data_hash,
            code_hash,
            (model_digest(segmenter, context),),
            plan.structure_stage,
            decode,
        ),
        output / "T3_structure",
        config.workers,
        config.seed,
        structure_epoch,
        target_detection,
        "line_f1",
        0.0,
    )
    train_distributed_stage(
        recognizer,
        config.abductive_recognition,
        context,
        config.precision,
        stage_identity(
            "resnet34",
            config.abductive_recognition,
            config,
            vocabulary,
            data_hash,
            code_hash,
            (model_digest(segmenter, context), model_digest(recognizer, context)),
            plan.recognition_stage,
            decode,
        ),
        output / "T4_abm",
        config.workers,
        config.seed,
        matching_epoch,
        complete_ocr,
        "negative_end_to_end_cer",
        0.33,
    )
    joint = train_joint_stages(
        output,
        config,
        recipe,
        context,
        data,
        segmenter,
        recognizer,
        decode,
        source_cache,
        data_hash,
        code_hash,
    )
    predictions, metrics = joint.predictions, joint.validation
    rounds = recorded_rounds(identity)
    snapshots: dict[str, list[dict[str, object]]] = {}
    for name, stage in (
        ("T3", config.structure),
        ("T4", config.abductive_recognition),
        ("T5", config.joint_segmentation),
        ("T6", config.refreshed_recognition),
    ):
        roots = [output / r.directory for r in rounds] if name in ("T5", "T6") else [output]
        snapshots[name] = [
            json.loads(
                (root / "pseudo" / name / f"epoch-{epoch:04d}" / "artifact.json").read_text()
            )
            for root in roots
            for epoch in range(1, stage.epochs + 1)
        ]
    replay_matches = False
    if context.primary:
        bundle = load_reference_bundle(output, context.device)
        first = target_val[0]
        replay_matches = (
            predict_page(
                first.page_id,
                read_rgb(first.image_path),
                bundle.segmenter,
                bundle.recognizer,
                vocabulary,
                context.device,
                bundle.origin.recorded_decode,
            )
            == predictions[0]
        )
    replay_matches = gather_objects(replay_matches, context)[0]
    checks = {
        "segmentation_loss_decreased": s0[-1].loss < s0[0].loss,
        "recognition_loss_decreased": r0[-1].loss < r0[0].loss,
        "source_detection_learned": best_validation_score(s0) > 0.05,
        "source_recognition_learned": best_validation_score(r0) > max(0.05, initial_accuracy),
        "all_weak_epochs_have_accepted_lines": all(
            cast(dict[str, int], record["statuses"]).get("accepted", 0) > 0
            for records in snapshots.values()
            for record in records
        ),
        "all_recognition_epochs_have_characters": all(
            int(cast(int, record["characters"])) > 0
            for name in ("T4", "T6")
            for record in snapshots[name]
        ),
        "pseudo_labels_refreshed_each_epoch": all(
            len(records) == stage.epochs * (len(rounds) if name in ("T5", "T6") else 1)
            for (name, records), stage in zip(
                snapshots.items(),
                (
                    config.structure,
                    config.abductive_recognition,
                    config.joint_segmentation,
                    config.refreshed_recognition,
                ),
            )
        ),
        "validation_has_predictions": int(cast(int, metrics["predicted_lines"])) > 0,
        "saved_models_reproduce_prediction": replay_matches,
    }
    if source_digest() != code_hash:
        raise RuntimeError(
            "Implementation changed during reference training; the run cannot validate this source"
        )
    report: dict[str, object] = {
        "stage_artifacts": stage_artifacts(
            output,
            (
                "T1_segmentation",
                "T2_recognition",
                "T3_structure",
                "T4_abm",
                *joint_stage_paths(rounds),
            ),
        ),
        "passed": all(checks.values()),
        "checks": checks,
        "recipe": recipe.value,
        "validation": metrics,
        "comparisons": joint.comparisons,
        "source_sha256": code_hash,
        "run_identity": identity,
        "session_elapsed_seconds": perf_counter() - started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    if context.primary:
        (output / "verification.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        print(json.dumps(report, ensure_ascii=False), flush=True)
    synchronize(context)
    return report
