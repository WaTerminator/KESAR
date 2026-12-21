"""Supervised T2 pretraining without segmentation or target adaptation."""

import json
import random
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from kesar.artifacts.checkpoints import (
    LAST_EPOCH,
    STAGE_SCHEMA,
    checkpoint_identity,
    checkpoint_name,
)
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, object_mapping, text_value, write_json
from kesar.artifacts.weights import (
    SOURCE_RECOGNITION_SCHEMA,
    inspect_source_recognition_stage,
    read_object,
    stage_artifacts,
)
from kesar.data.augmentation import CharacterAugmentation
from kesar.data.characters import CharacterSet
from kesar.data.datasets import CharacterCache
from kesar.data.manifests import read_pages
from kesar.data.tasks import training_data_identity
from kesar.data.vocabulary import read_vocabulary
from kesar.inference.distributed import (
    CropClassification,
    distributed_character_accuracy,
    distributed_crop_classifications,
)
from kesar.models.initialization import Initialization
from kesar.models.recognition import Recognizer
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    DistributedContext,
    load_distributed_weights,
    synchronize,
)
from kesar.training.config import PageLimits, ReferenceConfig
from kesar.training.engine import EpochInput, best_validation_score, train_distributed_stage
from kesar.training.inputs import (
    initialize_run,
    load_training_inputs,
    training_pages,
    verify_images,
)
from kesar.training.recipes import active_stages
from kesar.training.stages import (
    configuration_digest,
    recognition_epoch_input,
    shared_character_cache,
)
from kesar.training.validation import require_current_checks, require_matching_smoke


def source_smoke_config(
    config: ReferenceConfig, source_pages: int | None, validation_pages: int | None
) -> ReferenceConfig:
    """Use the formal T2 batch and learning schedule on a source-only subset."""
    if config.page_limits.target is not None:
        raise ValueError(
            "Use the formal or a source-only config for T2 smoke, without a target limit"
        )
    if source_pages is None and validation_pages is None:
        if config.page_limits.source is None:
            raise ValueError(
                "Limit T2 smoke using --source-pages and --validation-pages or a source-only smoke config"
            )
        return config
    if source_pages is None or validation_pages is None:
        raise ValueError("Specify --source-pages and --validation-pages together")
    if config.page_limits.source is not None or config.page_limits.validation is not None:
        raise ValueError("Specify source smoke page limits in the config or on the CLI, not both")
    return replace(config, page_limits=PageLimits(source_pages, None, validation_pages))


def source_run_identity(
    task: Path, config: ReferenceConfig, world_size: int, *, device_type: str = "cuda"
) -> dict[str, object]:
    config.validate_device(device_type)
    if task.resolve().name != config.task or config.page_limits.target is not None:
        raise ValueError("Source-only recognition requires its named task and no target page limit")
    return {
        "schema": SOURCE_RECOGNITION_SCHEMA,
        "stage_schema": STAGE_SCHEMA,
        "checkpoint_policy": LAST_EPOCH,
        "supervision": "source_characters_only",
        "stages": ["T2_recognition"],
        "active_stages": active_stages(config, world_size, {"recognition": None}),
        "task": str(task.resolve()),
        "config": asdict(config),
        "source_sha256": source_digest(),
        "entrypoint_sha256": file_hash(Path(__file__)),
        "world_size": world_size,
        "device_type": device_type,
        **training_data_identity(task),
    }


def source_validation(
    samples: CharacterSet, predictions: tuple[CropClassification, ...]
) -> dict[str, object]:
    """Count all source validation crops; OOV reference labels remain incorrect."""
    if not len(samples.labels) or tuple(item.index for item in predictions) != tuple(
        range(len(samples.labels))
    ):
        raise ValueError("Source validation predictions do not cover its crop cache")
    correct = sum(item.class_index == int(samples.labels[item.index]) for item in predictions)
    return {
        "samples": len(samples.labels),
        "correct": correct,
        "accuracy": correct / len(samples.labels),
        "oov": int((samples.labels < 0).sum()),
        "crop_provenance_sha256": samples.provenance_sha256,
    }


def run_source_recognition(
    task: Path,
    output: Path,
    config: ReferenceConfig,
    context: DistributedContext,
) -> dict[str, object]:
    if (output / "delivery/verification.json").exists():
        raise ValueError(
            f"Already delivered source recognition run cannot be overwritten: {output}"
        )
    identity = source_run_identity(
        task, config, context.world_size, device_type=context.device.type
    )
    code_hash = source_digest()
    configure_runtime()
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    started = perf_counter()
    data = training_pages(
        load_training_inputs(task, output, identity),
        config.page_limits,
        context,
        "source_recognition",
    )
    training, validation_pages = data.source_train, data.source_val
    vocabulary = data.vocabulary
    if context.primary:
        initialize_run(task, output, identity)
    synchronize(context)
    # Rank zero fills the shared ImageNet download cache before other ranks load.
    if not context.primary:
        synchronize(context)
    recognizer = Recognizer(len(vocabulary.tokens), config.initialization).to(context.device)
    if context.primary:
        synchronize(context)
    cache_path = output / "cache/source_train"
    samples = shared_character_cache(training, (), vocabulary, cache_path, context)
    source_cache = CharacterCache(
        cache_path, len(samples.labels), CharacterAugmentation.SOURCE, samples.provenance_sha256
    )
    validation = shared_character_cache(
        validation_pages, (), vocabulary, output / "cache/source_val", context
    )
    initial_accuracy = distributed_character_accuracy(recognizer, validation, context, 256)
    data_hash = configuration_digest(
        {"files": identity["data_files"], "page_limits": asdict(config.page_limits)}
    )
    model_identity = checkpoint_identity(
        "resnet34",
        vocabulary,
        data_hash,
        configuration_digest(
            {
                "schema": SOURCE_RECOGNITION_SCHEMA,
                "stage": asdict(config.recognition),
                "seed": config.seed,
                "precision": config.precision.value,
                "initialization": config.initialization.value,
                "source_sha256": code_hash,
            }
        ),
    )

    def accuracy() -> float:
        return distributed_character_accuracy(recognizer, validation, context, 256)

    def epoch_input(epoch: int) -> EpochInput:
        return recognition_epoch_input((source_cache,), config.recognition, config.seed + epoch)

    history = train_distributed_stage(
        recognizer,
        config.recognition,
        context,
        config.precision,
        model_identity,
        output / "T2_recognition",
        config.workers,
        config.seed,
        epoch_input,
        accuracy,
        "character_accuracy",
        0.67,
    )
    predictions = distributed_crop_classifications(recognizer, validation, context, 256)
    metrics = source_validation(validation, predictions)
    reloaded = Recognizer(len(vocabulary.tokens), Initialization.RANDOM).to(context.device)
    load_distributed_weights(
        output / "T2_recognition" / checkpoint_name(history[-1].epoch),
        reloaded,
        model_identity,
        epoch=history[-1].epoch,
    )
    replay = distributed_crop_classifications(reloaded, validation, context, 256)
    checks = {
        "source_recognition_learned": best_validation_score(history) > max(0.05, initial_accuracy),
        "source_loss_decreased": history[-1].loss < history[0].loss,
        "source_budget_complete": len(history) == config.recognition.epochs,
        "selected_accuracy_reproduced": metrics["accuracy"] == history[-1].validation_score,
        "saved_model_reproduces_predictions": predictions == replay,
        "only_source_recognition_stage": all(
            not (output / name).exists()
            for name in (
                "T1_segmentation",
                "T3_structure",
                "T4_recognition",
                "T5_osr",
                "T6_recognition",
            )
        ),
    }
    if source_digest() != code_hash:
        raise RuntimeError("Source changed during supervised recognition training")
    if context.primary:
        write_json(output / "source_predictions.json", [asdict(item) for item in predictions])
    synchronize(context)
    report: dict[str, object] = {
        "stage_artifacts": stage_artifacts(output, ("T2_recognition",)),
        "passed": all(checks.values()),
        "checks": checks,
        "source_sha256": code_hash,
        "run_identity": identity,
        "source_train_pages": len(training),
        "source_validation_pages": len(validation_pages),
        "source_validation_accuracy_at_entry": initial_accuracy,
        "validation": metrics,
        "source_predictions_sha256": file_hash(output / "source_predictions.json"),
        "session_elapsed_seconds": perf_counter() - started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    if context.primary:
        write_json(output / "verification.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    synchronize(context)
    return report


def evaluate_source_recognition(run: Path, output: Path, context: DistributedContext) -> None:
    """Rebuild source validation crops and replay the completed T2 in a new process."""
    if output.exists():
        raise FileExistsError(f"Choose a new source recognition delivery directory: {output}")
    identity = object_mapping(read_object(run / "run.json")["identity"], "source identity")
    task = Path(text_value(identity["task"], "source task"))
    stage = inspect_source_recognition_stage(run, task)
    report = read_object(run / "verification.json")
    if (
        identity["source_sha256"] != source_digest()
        or identity["world_size"] != context.world_size
        or identity["device_type"] != context.device.type
    ):
        raise ValueError(
            "Source delivery requires its recorded source, device and inference rank count"
        )
    configuration = object_mapping(identity["config"], "source configuration")
    limits = object_mapping(configuration["page_limits"], "source limits")
    limit = limits["validation"]
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError(f"Invalid source validation page limit: {limit!r}")
    configure_runtime()
    vocabulary = read_vocabulary(run / "vocabulary.json")
    pages = read_pages(task / "source_val.jsonl")[:limit]
    verify_images(pages, context)
    if identity.get("recognition_polarity", "original") != "original":
        raise ValueError(f"Unsupported recognition polarity in {run}")
    if configuration.get("recognition_architecture", "resnet34") != "resnet34":
        raise ValueError(f"Unsupported recognition architecture in {run}")
    samples = shared_character_cache(
        pages,
        (),
        vocabulary,
        output / "cache/source_val",
        context,
    )
    model = Recognizer(len(vocabulary.tokens), Initialization.RANDOM).to(context.device)
    load_distributed_weights(Path(stage.checkpoint), model, stage.identity, epoch=stage.best_epoch)
    predictions = distributed_crop_classifications(model, samples, context, 256)
    metrics = source_validation(samples, predictions)
    expected = json.loads((run / "source_predictions.json").read_text())
    if [asdict(item) for item in predictions] != expected or metrics != report["validation"]:
        raise ValueError(f"Independent source recognition delivery differs: {run}")
    if context.primary:
        write_json(output / "source_predictions.json", [asdict(item) for item in predictions])
        write_json(
            output / "verification.json",
            {
                "schema": SOURCE_RECOGNITION_SCHEMA,
                "passed": True,
                "source_sha256": source_digest(),
                "world_size": context.world_size,
                "run_verification_sha256": file_hash(run / "verification.json"),
                "source_predictions_sha256": file_hash(run / "source_predictions.json"),
                "predictions_exact": True,
                "metrics_exact": True,
                "validation": metrics,
            },
        )
    synchronize(context)


def require_source_smoke(path: Path, task: Path, expected: dict[str, object]) -> None:
    gate = read_object(path)
    identity = object_mapping(gate["run_identity"], "source smoke identity")
    require_current_checks(gate)
    inspect_source_recognition_stage(path.parent, task)
    delivery = read_object(path.parent / "delivery/verification.json")
    if (
        delivery.get("passed") is not True
        or delivery.get("schema") != SOURCE_RECOGNITION_SCHEMA
        or delivery.get("world_size") != expected["world_size"]
        or delivery.get("source_sha256") != source_digest()
        or delivery.get("run_verification_sha256") != file_hash(path)
        or delivery.get("predictions_exact") is not True
        or delivery.get("metrics_exact") is not True
        or delivery.get("validation") != gate["validation"]
        or delivery.get("source_predictions_sha256") != gate["source_predictions_sha256"]
    ):
        raise ValueError("Formal source pretraining requires independently delivered source smoke")
    require_matching_smoke(identity, expected)
