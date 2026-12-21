"""Train direct or ABM recognizers while retaining verified segmentation weights."""

import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from kesar.artifacts.checkpoints import LAST_EPOCH, STAGE_SCHEMA
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, number, object_mapping, text_value, write_json
from kesar.artifacts.weights import (
    RecognitionSource,
    SegmentationWeights,
    copy_frozen_weights,
    copy_stage_weights,
    read_object,
    stage_artifacts,
)
from kesar.data.augmentation import CharacterAugmentation
from kesar.data.characters import recognition_coverage
from kesar.data.datasets import CharacterCache
from kesar.data.images import read_rgb
from kesar.data.manifests import read_pages, require_target_lines
from kesar.data.tasks import checked_data_files, training_data_identity
from kesar.evaluation import evaluate_pages
from kesar.inference.bundles import load_recognition_bundle
from kesar.inference.config import DecodeConfig, decode_record
from kesar.inference.distributed import distributed_character_accuracy, ocr_predictions
from kesar.inference.page import predict_page
from kesar.models.initialization import Initialization
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    DistributedContext,
    gather_objects,
    load_distributed_weights,
    model_digest,
    synchronize,
)
from kesar.training.config import ReferenceConfig, read_stage_config
from kesar.training.engine import EpochInput, best_validation_score, train_distributed_stage
from kesar.training.inputs import (
    initialize_run,
    load_training_inputs,
    training_pages,
    verify_images,
)
from kesar.training.recipes import MatchingTeacher, Recipe, active_stages, recipe_plan, teacher_plan
from kesar.training.stages import (
    adaptation_recognition_epoch_input,
    configuration_digest,
    recognition_epoch_input,
    shared_character_cache,
    stage_identity,
)
from kesar.training.teacher import distributed_pseudo_snapshot
from kesar.types import PageRecord

SCHEMA = "reference-recognition-v2"


@dataclass(frozen=True)
class TargetSupervision:
    source_unseen: int
    bridgeable_unseen: int


def target_supervision(
    pages: tuple[PageRecord, ...], source_tokens: frozenset[str], distance: int
) -> TargetSupervision:
    """Count unseen positions between possible source anchors, including START but no END."""
    unseen = bridgeable = 0
    for page in pages:
        for line in page.lines:
            if line.ignore_reason is not None:
                continue
            left = -1
            for right, token in enumerate(line.text):
                if token not in source_tokens:
                    unseen += 1
                    continue
                if right - left <= distance:
                    bridgeable += right - left - 1
                left = right
    return TargetSupervision(unseen, bridgeable)


def run_identity(
    task: Path,
    config: ReferenceConfig,
    source: SegmentationWeights,
    decode: DecodeConfig,
    world_size: int,
    recipe: Recipe,
    pretrained: RecognitionSource | None,
    *,
    device_type: str = "cuda",
) -> dict[str, object]:
    config.validate_device(device_type)
    if recipe not in (Recipe.B1, Recipe.B2) or (recipe == Recipe.B2) != (pretrained is not None):
        raise ValueError("Recognition supports B1 pretraining or B2 with a verified T2 source")
    if pretrained is not None:
        if pretrained.t2.identity.model != "resnet34":
            raise ValueError("Pretrained recognition architecture differs from the requested model")
        if pretrained.task != str(task.resolve()) or pretrained.data_files != source.data_files:
            raise ValueError("Pretrained recognition and segmentation must use the same task data")
        parent_config = read_object(Path(pretrained.directory) / "T2_recognition/artifact.json")[
            "config"
        ]
        if (
            all(value is None for value in asdict(config.page_limits).values())
            and read_stage_config(parent_config, "retained source T2") != config.recognition
        ):
            raise ValueError("Formal B2 recognition must retain its source T2 training recipe")
    return {
        "schema": SCHEMA,
        "stage_schema": STAGE_SCHEMA,
        "checkpoint_policy": LAST_EPOCH,
        "task": str(task.resolve()),
        "recipe": recipe.value,
        "active_stages": active_stages(
            config,
            world_size,
            {"recognition": None, "abductive_recognition": recipe_plan(recipe).recognition_stage}
            if pretrained is None
            else {"abductive_recognition": recipe_plan(recipe).recognition_stage},
        ),
        "scope": (
            "Reused T2 source recognizer and T4 ABM recognition; frozen T3 segmentation"
            if pretrained is not None
            else "T2 source recognition and T4 direct-match recognition; frozen T3 segmentation"
        ),
        "config": asdict(config),
        "decode": decode_record(decode),
        "segmentation_source": asdict(source),
        "recognition_source": asdict(pretrained) if pretrained is not None else None,
        "source_sha256": source_digest(),
        "entrypoint_sha256": file_hash(Path(__file__)),
        "world_size": world_size,
        "device_type": device_type,
        **training_data_identity(task),
    }


def run_recognition(
    task: Path,
    output: Path,
    config: ReferenceConfig,
    source: SegmentationWeights,
    decode: DecodeConfig,
    context: DistributedContext,
    recipe: Recipe,
    pretrained: RecognitionSource | None,
) -> dict[str, object]:
    if (output / "delivery/verification.json").exists():
        raise ValueError(f"Already delivered recognition run cannot be overwritten: {output}")
    if task.resolve().name != config.task or source.task != str(task.resolve()):
        raise ValueError("Recognition task, configuration and pretrained source differ")
    configure_runtime()
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    started = perf_counter()
    identity = run_identity(
        task,
        config,
        source,
        decode,
        context.world_size,
        recipe,
        pretrained,
        device_type=context.device.type,
    )
    plan = recipe_plan(recipe)
    code_hash = source_digest()
    prepared = load_training_inputs(task, output, identity)
    data = training_pages(prepared, config.page_limits, context, "recognition")
    source_train, source_val = data.source_train, data.source_val
    target_train, target_val = data.target_train, data.target_val
    vocabulary = data.vocabulary
    source_tokens = frozenset(
        character.token for page in prepared.source_train for character in page.characters
    )
    if context.primary:
        initialize_run(task, output, identity)
        copy_frozen_weights(source, output / "pretrained")
        if pretrained is not None:
            copy_stage_weights(pretrained.t2, output / "pretrained")
    synchronize(context)
    teacher = teacher_plan(plan.recognition_stage, config)
    assert isinstance(teacher, MatchingTeacher)
    available = target_supervision(target_train, source_tokens, teacher.anchor_distance)
    full = target_supervision(prepared.target_train, source_tokens, teacher.anchor_distance)
    if context.primary:
        print(
            json.dumps(
                {"event": "target_supervision", "full": asdict(full), "active": asdict(available)}
            ),
            flush=True,
        )
    segmenter = Segmenter(Initialization.RANDOM).to(context.device)
    load_distributed_weights(
        output / "pretrained/T3_structure.pt",
        segmenter,
        source.t3.identity,
        epoch=source.t3.best_epoch,
    )
    segmenter.eval().requires_grad_(False)
    frozen_digest = model_digest(segmenter, context)
    if not context.primary:
        synchronize(context)
    recognizer = Recognizer(
        len(vocabulary.tokens),
        config.initialization if pretrained is None else Initialization.RANDOM,
    ).to(context.device)
    if context.primary:
        synchronize(context)
    source_cache_path = output / "cache/source_train"
    samples = shared_character_cache(source_train, (), vocabulary, source_cache_path, context)
    source_cache = CharacterCache(
        source_cache_path,
        len(samples.labels),
        CharacterAugmentation.SOURCE,
        samples.provenance_sha256,
    )
    validation = shared_character_cache(
        source_val,
        (),
        vocabulary,
        output / "cache/source_val",
        context,
    )
    if pretrained is not None:
        load_distributed_weights(
            output / "pretrained/T2_recognition.pt",
            recognizer,
            pretrained.t2.identity,
            epoch=pretrained.t2.best_epoch,
        )
    initial_accuracy = distributed_character_accuracy(recognizer, validation, context, 256)
    data_hash = configuration_digest(
        {"files": identity["data_files"], "page_limits": asdict(config.page_limits)}
    )

    def source_accuracy() -> float:
        return distributed_character_accuracy(recognizer, validation, context, 256)

    def source_epoch(epoch: int) -> EpochInput:
        return recognition_epoch_input((source_cache,), config.recognition, config.seed + epoch)

    source_checks: dict[str, bool]
    if pretrained is None:
        t2 = train_distributed_stage(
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
            source_epoch,
            source_accuracy,
            "character_accuracy",
            0.67,
        )
        source_checks = {
            "source_recognition_learned": best_validation_score(t2) > max(0.05, initial_accuracy),
            "source_loss_decreased": t2[-1].loss < t2[0].loss,
            "source_budget_complete": len(t2) == config.recognition.epochs,
        }
    else:
        source_checks = {
            "pretrained_source_recognition_verified": initial_accuracy > 0.05,
            "source_budget_complete": pretrained.t2.completed_epochs
            >= pretrained.t2.best_epoch
            > 0,
            "source_recognition_not_retrained": not (output / "T2_recognition").exists(),
        }

    def target_accuracy() -> float:
        predictions = ocr_predictions(
            target_val, segmenter, recognizer, vocabulary, context, decode
        )
        return -number(evaluate_pages(target_val, predictions, 0.5)["cer"], "CER")

    def target_epoch(epoch: int) -> EpochInput:
        pseudo = distributed_pseudo_snapshot(
            target_train,
            teacher,
            segmenter,
            recognizer,
            vocabulary,
            context,
            epoch + 1,
            output / "pseudo/T4" / f"epoch-{epoch + 1:04d}",
            config.pseudo_workers,
            decode,
        )
        coverage = recognition_coverage(pseudo, source_tokens)
        if (
            epoch == 0
            and available.bridgeable_unseen
            and not coverage.propagated_source_unseen_characters
        ):
            raise ValueError(
                "Initial ABM teacher propagated no source-unseen labels despite available anchors: "
                f"task={config.task}, supervision={asdict(available)!r}, coverage={asdict(coverage)!r}"
            )
        if context.primary:
            write_json(
                output / "pseudo/T4" / f"epoch-{epoch + 1:04d}" / "recognition_coverage.json",
                asdict(coverage),
            )
            print(
                json.dumps(
                    {"event": "recognition_coverage", "epoch": epoch + 1, **asdict(coverage)}
                ),
                flush=True,
            )
        path = output / "cache/T4" / f"epoch-{epoch + 1:04d}"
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

    t4 = train_distributed_stage(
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
            (frozen_digest, model_digest(recognizer, context)),
            plan.recognition_stage,
            decode,
        ),
        output / "T4_recognition",
        config.workers,
        config.seed,
        target_epoch,
        target_accuracy,
        "negative_end_to_end_cer",
        0.33,
    )
    predictions = ocr_predictions(target_val, segmenter, recognizer, vocabulary, context, decode)
    metrics = evaluate_pages(target_val, predictions, 0.5)
    snapshots = [
        read_object(output / "pseudo/T4" / f"epoch-{epoch:04d}/artifact.json")
        for epoch in range(1, config.abductive_recognition.epochs + 1)
    ]
    coverage_history = [
        read_object(output / "pseudo/T4" / f"epoch-{epoch:04d}" / "recognition_coverage.json")
        for epoch in range(1, config.abductive_recognition.epochs + 1)
    ]
    replay = False
    if context.primary:
        bundle = load_recognition_bundle(output, context.device)
        first = target_val[0]
        replay = (
            predict_page(
                first.page_id,
                read_rgb(first.image_path),
                bundle.segmenter,
                bundle.recognizer,
                vocabulary,
                context.device,
                decode,
            )
            == predictions[0]
        )
    checks = {
        **source_checks,
        "recognition_budget_complete": len(t4) == config.abductive_recognition.epochs,
        "all_target_epochs_have_characters": all(
            number(item["characters"], "characters") > 0 for item in snapshots
        ),
        "segmentation_weights_unchanged": model_digest(segmenter, context) == frozen_digest,
        "saved_models_reproduce_prediction": gather_objects(replay, context)[0],
        "validation_has_predictions": number(metrics["predicted_lines"], "predicted lines") > 0,
        "only_recognition_stages": all(
            not (output / name).exists()
            for name in ("T1_segmentation", "T3_structure", "T5_osr", "T6_recognition")
        ),
    }
    if available.bridgeable_unseen:
        checks["abm_propagates_source_unseen_supervision"] = any(
            number(
                item["propagated_source_unseen_characters"], "propagated source-unseen characters"
            )
            > 0
            for item in coverage_history
        )
    if source_digest() != code_hash:
        raise RuntimeError("Source changed during recognition training")
    report: dict[str, object] = {
        "stage_artifacts": stage_artifacts(
            output, ("T4_recognition",) if pretrained else ("T2_recognition", "T4_recognition")
        ),
        "passed": all(checks.values()),
        "checks": checks,
        "recipe": recipe.value,
        "source_sha256": code_hash,
        "run_identity": identity,
        "validation": metrics,
        "segmentation_model_sha256": frozen_digest,
        "pseudo_characters_by_epoch": [item["characters"] for item in snapshots],
        "recognition_coverage_by_epoch": coverage_history,
        "target_supervision": {"full": asdict(full), "active": asdict(available)},
        "source_validation_accuracy_at_entry": initial_accuracy,
        "session_elapsed_seconds": perf_counter() - started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    if context.primary:
        copy_frozen_weights(source, output / "pretrained")
        if pretrained is not None:
            copy_stage_weights(pretrained.t2, output / "pretrained")
        with (output / "validation_predictions.jsonl").open("w") as stream:
            for prediction in predictions:
                stream.write(json.dumps(asdict(prediction), ensure_ascii=False) + "\n")
        write_json(output / "verification.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    synchronize(context)
    return report


def evaluate_saved(
    run: Path, output: Path, decode: DecodeConfig, context: DistributedContext
) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new recognition delivery directory: {output}")
    report = read_object(run / "verification.json")
    recorded = read_object(run / "run.json")["identity"]
    if report.get("passed") is not True or report.get("run_identity") != recorded:
        raise ValueError(f"Recognition run has not passed verification: {run}")
    identity = object_mapping(report["run_identity"], "recognition identity")
    if (
        identity["source_sha256"] != source_digest()
        or identity["decode"] != decode_record(decode)
        or identity["device_type"] != context.device.type
        or identity["world_size"] != context.world_size
    ):
        raise ValueError(
            "Recognition delivery requires the recorded source, decoder, device and rank count"
        )
    config = object_mapping(identity["config"], "recognition config")
    limits = object_mapping(config["page_limits"], "recognition page limits")
    limit = limits["validation"]
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError(f"Invalid recorded validation page limit: {limit!r}")
    task = Path(text_value(identity["task"], "recognition task"))
    files = checked_data_files(task, identity)
    if files != identity["data_files"]:
        raise ValueError(f"Recognition data manifests changed: {task}")
    pages = read_pages(task / "target_val.jsonl")[:limit]
    require_target_lines(pages, "val")
    verify_images(pages, context)
    configure_runtime()
    bundle = load_recognition_bundle(run, context.device, report=report)
    predictions = ocr_predictions(
        pages, bundle.segmenter, bundle.recognizer, bundle.vocabulary, context, decode
    )
    metrics = evaluate_pages(pages, predictions, 0.5)
    actual = [json.loads(json.dumps(asdict(item), ensure_ascii=False)) for item in predictions]
    expected = [
        json.loads(line) for line in (run / "validation_predictions.jsonl").read_text().splitlines()
    ]
    if actual != expected or metrics != report["validation"]:
        raise ValueError(f"Independent recognition delivery differs: {run}")
    if context.primary:
        output.mkdir(parents=True)
        write_json(
            output / "verification.json",
            {
                "passed": True,
                "source_sha256": source_digest(),
                "world_size": context.world_size,
                "run_verification_sha256": file_hash(run / "verification.json"),
                "predictions_exact": True,
                "metrics_exact": True,
                "validation": metrics,
            },
        )
    synchronize(context)
