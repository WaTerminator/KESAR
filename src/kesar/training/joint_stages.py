"""Paired T5 segmentation refinement and T6 recognition refresh."""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from kesar.artifacts.joint import joint_rounds, prediction_path
from kesar.artifacts.predictions import write_predictions
from kesar.artifacts.serialization import file_hash, number, write_json
from kesar.data.augmentation import CharacterAugmentation, SegmentationAugmentation
from kesar.data.characters import recognition_coverage
from kesar.data.datasets import CharacterCache, source_records, target_records
from kesar.data.quadrilateral_records import submitted_source_records
from kesar.data.tasks import PreparedTask
from kesar.evaluation import evaluate_pages
from kesar.inference.config import DecodeConfig
from kesar.inference.distributed import ocr_predictions
from kesar.inference.structure_regions import StructureProcedure
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.runtime.distributed import DistributedContext, model_digest, synchronize
from kesar.training.config import ReferenceConfig, StageBudget
from kesar.training.engine import EPOCH_SEED_STRIDE, EpochInput, train_distributed_stage
from kesar.training.recipes import MatchingTeacher, Recipe, recipe_plan, teacher_plan
from kesar.training.refresh import RefreshInputs, prepare_refresh_inputs
from kesar.training.stages import (
    refresh_epoch_input,
    segmentation_epoch_input,
    shared_character_cache,
    stage_identity,
)
from kesar.training.teacher import distributed_pseudo_snapshot
from kesar.types import PagePrediction


@dataclass(frozen=True)
class JointResult:
    predictions: tuple[PagePrediction, ...]
    validation: dict[str, object]
    comparisons: dict[str, dict[str, object]]


def train_joint_stages(
    output: Path,
    config: ReferenceConfig,
    recipe: Recipe,
    context: DistributedContext,
    data: PreparedTask,
    segmenter: Segmenter,
    recognizer: Recognizer,
    decode: DecodeConfig,
    source_cache: CharacterCache,
    data_hash: str,
    code_hash: str,
) -> JointResult:
    """Use the same engine for a six-stage run and an independently delivered T3/T4 pair."""
    plan = recipe_plan(recipe)
    vocabulary = data.vocabulary
    rounds = joint_rounds(config.joint_rounds)
    t5, t6 = config.joint_segmentation, config.refreshed_recognition
    detection_teacher = teacher_plan(plan.joint_stage, config)
    recognition_teacher = teacher_plan(plan.recognition_stage, config)
    sources = (
        submitted_source_records(data.source_train)
        if plan.joint_stage != "raw" and config.ske_procedure == StructureProcedure.RECTIFIED_QUADS
        else source_records(data.source_train, SegmentationAugmentation.SOURCE_ADAPTATION)
    )
    source_tokens = frozenset(c.token for p in data.source_train for c in p.characters)
    transcript_count = sum(
        len(line.text) for p in data.target_train for line in p.lines if line.ignore_reason is None
    )

    def predict() -> tuple[PagePrediction, ...]:
        return ocr_predictions(data.target_val, segmenter, recognizer, vocabulary, context, decode)

    def validate_endpoint() -> float:
        return -number(evaluate_pages(data.target_val, predict(), 0.5)["cer"], "validation CER")

    comparisons: dict[str, dict[str, object]] = {}

    def record(
        pair: str, segmenter_hash: str, recognizer_hash: str
    ) -> tuple[tuple[PagePrediction, ...], dict[str, object]]:
        predictions = predict()
        metrics = evaluate_pages(data.target_val, predictions, 0.5)
        path = prediction_path(output, pair, rounds[-1])
        if context.primary:
            write_predictions(path, predictions)
            print(json.dumps({"event": "joint_validation", "pair": pair, **metrics}), flush=True)
        synchronize(context)
        comparisons[pair] = {
            "validation": metrics,
            "predictions_sha256": file_hash(path),
            "segmenter_sha256": segmenter_hash,
            "recognizer_sha256": recognizer_hash,
        }
        return predictions, metrics

    def segmentation_epoch(epoch: int) -> EpochInput:
        pseudo = distributed_pseudo_snapshot(
            data.target_train,
            detection_teacher,
            segmenter,
            recognizer if plan.joint_stage == "osr" else None,
            vocabulary,
            context,
            epoch + 1,
            directory / "pseudo/T5" / f"epoch-{epoch + 1:04d}",
            config.pseudo_workers,
            decode,
        )
        return segmentation_epoch_input(
            sources + target_records(data.target_train, pseudo, osr_scope=config.osr_scope),
            t5,
            config.patch_size,
            round_config.seed + epoch,
            len(sources),
        )

    refresh: RefreshInputs | None

    def recognition_epoch(epoch: int) -> EpochInput:
        nonlocal refresh
        if refresh is None:
            if not isinstance(recognition_teacher, MatchingTeacher):
                raise ValueError("T6 requires a matching teacher")
            refresh = prepare_refresh_inputs(
                Path(scratch),
                data.target_train,
                recognition_teacher,
                segmenter,
                t5_digest,
                decode,
                context,
            )
        epoch_name = f"epoch-{epoch + 1:04d}"
        pseudo = distributed_pseudo_snapshot(
            data.target_train,
            recognition_teacher,
            segmenter,
            recognizer,
            vocabulary,
            context,
            epoch + 1,
            directory / "pseudo/T6" / epoch_name,
            config.pseudo_workers,
            decode,
            refresh=refresh,
        )
        cache_path = directory / "cache/T6" / epoch_name
        samples = shared_character_cache(
            data.target_train,
            pseudo,
            vocabulary,
            cache_path,
            context,
            selected_pixels=refresh.accepted_pixels,
        )
        target = CharacterCache(
            cache_path, len(samples.labels), CharacterAugmentation.PSEUDO, samples.provenance_sha256
        )
        inputs = refresh_epoch_input(
            (source_cache, target),
            t6,
            round_config.seed + epoch,
            transcript_count,
            config.recognition_logit_adjustment,
            len(vocabulary.tokens),
        )
        if context.primary:
            coverage = {
                **asdict(recognition_coverage(pseudo, source_tokens)),
                "accepted_characters": target.count,
                "transcript_characters": transcript_count,
                "source_draws": inputs.batches.source_draws,
                "target_draws": inputs.batches.target_draws,
                "target_repeat_factor": inputs.batches.target_draws / target.count,
            }
            write_json(directory / "pseudo/T6" / epoch_name / "recognition_coverage.json", coverage)
            print(
                json.dumps({"event": "refresh_coverage", "epoch": epoch + 1, **coverage}),
                flush=True,
            )
        return inputs

    # The previous endpoints are both the next initialization and the next teachers.
    # Each block starts a fresh optimizer, schedule and (where configured) EMA.
    segmenter.eval().requires_grad_(False)
    recognizer.eval().requires_grad_(False)
    segmenter_hash = model_digest(segmenter, context)
    recognizer_hash = model_digest(recognizer, context)
    predictions, metrics = record("t3_t4", segmenter_hash, recognizer_hash)
    for current in rounds:
        directory = output / current.directory
        offset = (current.index - 1) * max(t5.epochs, t6.epochs) * EPOCH_SEED_STRIDE
        round_config = replace(config, seed=config.seed + offset)
        if context.primary:
            print(
                json.dumps(
                    {
                        "event": "joint_round",
                        "round": current.index,
                        "rounds": current.total,
                        "seed": round_config.seed,
                    }
                ),
                flush=True,
            )
        segmenter.requires_grad_(True)
        segmentation = train_distributed_stage(
            segmenter,
            t5,
            context,
            config.precision,
            stage_identity(
                "resnet50_unetpp",
                t5,
                round_config,
                vocabulary,
                data_hash,
                code_hash,
                (segmenter_hash, recognizer_hash),
                plan.joint_stage,
                decode,
            ),
            directory / "T5_osr",
            config.workers,
            round_config.seed,
            segmentation_epoch,
            validate_endpoint,
            "negative_end_to_end_cer",
            0.0,
            StageBudget(t5.epochs, t5.epochs),
        )
        if model_digest(recognizer, context) != recognizer_hash:
            raise RuntimeError(f"Frozen recognizer changed during T5 round {current.index}")
        segmenter.eval().requires_grad_(False)
        t5_digest = model_digest(segmenter, context)
        _, intermediate = record(current.segmentation, t5_digest, recognizer_hash)
        if -number(intermediate["cer"], "T5 CER") != segmentation[-1].validation_score:
            raise RuntimeError("Restored T5 does not reproduce endpoint validation CER")

        # Crops can be shared across T6 epochs, never across segmentation updates.
        refresh = None
        recognizer.requires_grad_(True)
        with TemporaryDirectory(dir=directory, prefix=".t6-inputs-") as scratch:
            recognition = train_distributed_stage(
                recognizer,
                t6,
                context,
                config.precision,
                stage_identity(
                    "resnet34",
                    t6,
                    round_config,
                    vocabulary,
                    data_hash,
                    code_hash,
                    (t5_digest, recognizer_hash),
                    plan.recognition_stage,
                    decode,
                ),
                directory / "T6_recognition",
                config.workers,
                round_config.seed,
                recognition_epoch,
                validate_endpoint,
                "negative_end_to_end_cer",
                0.33,
                StageBudget(t6.epochs, t6.epochs),
            )
        if model_digest(segmenter, context) != t5_digest:
            raise RuntimeError(f"Frozen segmenter changed during T6 round {current.index}")
        recognizer.eval().requires_grad_(False)
        segmenter_hash = t5_digest
        recognizer_hash = model_digest(recognizer, context)
        predictions, metrics = record(current.recognition, segmenter_hash, recognizer_hash)
        if -number(metrics["cer"], "T6 CER") != recognition[-1].validation_score:
            raise RuntimeError("Restored T6 does not reproduce endpoint validation CER")
    return JointResult(predictions, metrics, comparisons)
