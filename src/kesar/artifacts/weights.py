"""Validate completed source stages and copy immutable weights for new stages."""

import json
import shutil
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import TypeAlias

from kesar.artifacts.checkpoints import (
    LAST_EPOCH,
    STAGE_SCHEMA,
    CheckpointIdentity,
    InferenceWeights,
    checkpoint_digests,
    checkpoint_identity,
    checkpoint_name,
    positive_integer,
    read_checkpoint_identity,
    read_stage_weights,
)
from kesar.artifacts.joint import JOINT_STAGES, JointRound, recorded_rounds
from kesar.artifacts.serialization import (
    configuration_digest,
    file_hash,
    number,
    object_list,
    object_mapping,
    text_value,
)
from kesar.data.tasks import checked_data_files
from kesar.data.vocabulary import read_vocabulary

SOURCE_RECOGNITION_SCHEMA = "source-recognition-v1"
SEGMENTATION_SCHEMA = "reference-segmentation-v2"
JOINT_SCHEMA = "joint-optimization-v1"


def _recognition_model_name(configuration: dict[str, object]) -> str:
    architecture = text_value(
        configuration.get("recognition_architecture", "resnet34"),
        "recognition architecture",
    )
    if architecture != "resnet34":
        raise ValueError(f"Unsupported recognition architecture: {architecture!r}")
    return architecture


@dataclass(frozen=True)
class FrozenStage:
    stage: str
    checkpoint: str
    checkpoint_sha256: str
    artifact_sha256: str
    identity: CheckpointIdentity
    best_epoch: int
    completed_epochs: int


@dataclass(frozen=True)
class CheckpointSelection:
    evidence: str
    evidence_sha256: str
    policy: str
    original_best_epoch: int


@dataclass(frozen=True)
class SegmentationSource:
    directory: str
    task: str
    training_source_sha256: str
    git_revision: str
    run_sha256: str
    verification_sha256: str
    delivery_sha256: str
    data_files: dict[str, str]
    t1: FrozenStage
    t3: FrozenStage
    selection: CheckpointSelection | None = None


@dataclass(frozen=True)
class StagedExecution:
    """Record the executed budget independently of the original schedule."""

    completed_epochs: int
    schedule_epochs: int
    validate_every: int
    world_size: int
    precision: str


@dataclass(frozen=True)
class StagedSelection:
    evidence: str
    evidence_sha256: str
    policy: str
    inference_parameters: str


@dataclass(frozen=True)
class StagedSegmentationSource:
    """A reviewed staged SKE checkpoint, without claiming a completed B1 run."""

    directory: str
    task: str
    training_source_sha256: str
    git_revision: str
    run_sha256: str
    plan_sha256: str
    progress_sha256: str
    data_files: dict[str, str]
    t1: FrozenStage
    t3: FrozenStage
    execution: StagedExecution
    selection: StagedSelection


SegmentationWeights: TypeAlias = SegmentationSource | StagedSegmentationSource


@dataclass(frozen=True)
class RecognitionSource:
    directory: str
    task: str
    training_source_sha256: str
    git_revision: str
    run_sha256: str
    verification_sha256: str
    delivery_sha256: str
    progress_sha256: str
    data_files: dict[str, str]
    t2: FrozenStage


def read_object(path: Path) -> dict[str, object]:
    return object_mapping(json.loads(path.read_text()), str(path))


STAGE_KEYS = {
    "T1_segmentation": "segmentation",
    "T2_recognition": "recognition",
    "T3_structure": "structure",
    "T4_recognition": "abductive_recognition",
    "T5_osr": "joint_segmentation",
    "T6_recognition": "refreshed_recognition",
}


@dataclass(frozen=True)
class LoadedStage:
    frozen: FrozenStage
    weights: InferenceWeights


def stage_artifacts(run: Path, stages: tuple[str, ...]) -> dict[str, str]:
    return {stage: file_hash(run / stage / "artifact.json") for stage in stages}


def selected_epoch(artifact: dict[str, object]) -> int:
    """Legacy stages delivered their validation maximum. New ones deliver the endpoint."""
    if "checkpoint_policy" not in artifact:
        if "selected_epoch" in artifact or "selected_checkpoint_sha256" in artifact:
            raise ValueError("Selected checkpoint is missing its policy")
        return positive_integer(artifact["best_epoch"], "best epoch")
    epoch = positive_integer(artifact.get("selected_epoch"), "selected epoch")
    if artifact["checkpoint_policy"] != LAST_EPOCH or epoch != artifact["completed_epochs"]:
        raise ValueError("Expected the fixed last epoch")
    return epoch


def _validate_structure_budget(
    directory: Path,
    artifact: dict[str, object],
    progress: dict[str, object],
    report: dict[str, object],
    epochs: int,
    history: list[dict[str, object]],
) -> None:
    execution = object_mapping(report.get("execution"), "segmentation execution")
    period = execution.get("validate_every")
    completed = len(history)
    if (
        set(execution) != {"validate_every", "stop_after_epoch"}
        or not 1 <= completed <= epochs
        or type(period) is not int
        or period < 1
        or type(execution.get("stop_after_epoch")) is not int
        or execution.get("stop_after_epoch") != completed
        or artifact.get("execution") != execution
        or progress.get("execution") != execution
        or artifact.get("schedule_complete") is not (completed == epochs)
    ):
        raise ValueError(f"Inconsistent execution budget: {directory}")
    scored: list[int] = []
    for index, row in enumerate(history, 1):
        score = row.get("validation_score")
        if score is None:
            if index % period == 0 or index == completed:
                raise ValueError(f"Missing validation at epoch {index}: {directory}")
        else:
            if not 0.0 <= number(score, "validation score") <= 1.0:
                raise ValueError(f"Invalid line F1 at epoch {index}: {directory}")
            scored.append(index)
    selected = selected_epoch(artifact)
    if (
        report.get("best_epoch") != artifact.get("best_epoch")
        or report.get("selected_epoch", report.get("best_epoch")) != selected
        or report.get("validation_epochs") != scored
        or object_mapping(report.get("validation"), "T3 validation summary").get("f1")
        != history[selected - 1]["validation_score"]
    ):
        raise ValueError(f"Inconsistent T3 validation summary: {directory}")


def _validate_stage_index(
    directory: Path,
    relative: str,
    run_identity: dict[str, object],
    artifact: dict[str, object],
    progress: dict[str, object],
    report: dict[str, object] | None,
    artifact_digest: str,
) -> dict[str, str] | None:
    records = (run_identity, artifact, progress)
    if all("stage_schema" not in record for record in records):
        # Historical runs predate per-epoch hashes. Never infer a missing modern index.
        if (
            "checkpoints" in progress
            or "best_checkpoint_sha256" in artifact
            or "progress_sha256" in artifact
            or (report is not None and "stage_artifacts" in report)
        ):
            raise ValueError(f"Missing stage schema: {directory}")
        return None
    if any(record.get("stage_schema") != STAGE_SCHEMA for record in records):
        raise ValueError(f"Inconsistent checkpoint schema: {directory}")
    digests = checkpoint_digests(progress, directory)
    if (
        artifact.get("progress_sha256") != file_hash(directory / "progress.json")
        or artifact.get("best_checkpoint_sha256")
        != digests[text_value(artifact["best_checkpoint"], "best checkpoint")]
        or (
            artifact.get("checkpoint_policy") == LAST_EPOCH
            and artifact.get("selected_checkpoint_sha256")
            != digests[checkpoint_name(selected_epoch(artifact))]
        )
        or (
            report is not None
            and object_mapping(report.get("stage_artifacts"), "stage artifacts").get(relative)
            != artifact_digest
        )
    ):
        raise ValueError(f"Stage or progress evidence changed: {directory}")
    return digests


def stage_checkpoint(
    run: Path,
    relative: str,
    run_identity: dict[str, object],
    artifact: dict[str, object],
    progress: dict[str, object],
    report: dict[str, object] | None,
    epoch: int,
) -> tuple[Path, str, str]:
    """Check the recorded index and weights without deserializing the tensors."""
    directory = run / relative
    artifact_digest = file_hash(directory / "artifact.json")
    index = _validate_stage_index(
        directory, relative, run_identity, artifact, progress, report, artifact_digest
    )
    checkpoint = directory / checkpoint_name(epoch)
    digest = file_hash(checkpoint)
    if index is not None and digest != index[checkpoint.name]:
        raise ValueError(f"Checkpoint content changed: {checkpoint}")
    return checkpoint, digest, artifact_digest


def load_stage(
    run: Path,
    stage: str,
    run_identity: dict[str, object],
    report: dict[str, object] | None,
    *,
    epoch: int | None = None,
    joint_round: JointRound | None = None,
) -> LoadedStage:
    """Read a completed stage without requiring the original training data or checkout."""
    relative = stage
    if stage in JOINT_STAGES:
        rounds = recorded_rounds(run_identity)
        current = joint_round or rounds[-1]
        if current not in rounds:
            raise ValueError(f"Invalid joint round: {current}")
        relative = str(current.directory / stage)
    elif joint_round is not None:
        raise ValueError(f"Unexpected joint round for {stage}")
    directory = run / relative
    config = object_mapping(run_identity["config"], "run configuration")
    configuration = object_mapping(config[STAGE_KEYS[stage]], stage)
    model = (
        "resnet50_unetpp"
        if stage in {"T1_segmentation", "T3_structure", "T5_osr"}
        else _recognition_model_name(config)
    )
    files = object_mapping(run_identity["data_files"], "data files")
    if file_hash(run / "vocabulary.json") != files["vocabulary.json"]:
        raise ValueError(f"Training vocabulary changed: {run}")
    data_hash = configuration_digest({"files": files, "page_limits": config["page_limits"]})
    artifact = read_object(directory / "artifact.json")
    progress = read_object(directory / "progress.json")
    identity = read_checkpoint_identity(artifact["identity"], str(directory))
    expected = checkpoint_identity(
        model, read_vocabulary(run / "vocabulary.json"), data_hash, identity.config_sha256
    )
    history = [object_mapping(item, stage) for item in object_list(progress["history"], stage)]
    best = positive_integer(artifact.get("best_epoch"), "best epoch")
    epochs = positive_integer(configuration.get("epochs"), "stage epochs")
    completed = len(history)
    if artifact.get("checkpoint_policy") != run_identity.get("checkpoint_policy"):
        raise ValueError(f"Checkpoint policy changed: {directory}")
    if stage == "T3_structure" and run_identity["schema"] == SEGMENTATION_SCHEMA:
        if report is None:
            raise ValueError(f"Missing T3 execution report: {run}")
        _validate_structure_budget(directory, artifact, progress, report, epochs, history)
    elif stage in JOINT_STAGES and run_identity.get("checkpoint_policy") == LAST_EPOCH:
        endpoint = {"stop_after_epoch": epochs, "validate_every": epochs}
        if (
            completed != epochs
            or artifact.get("execution") != endpoint
            or progress.get("execution") != endpoint
            or artifact.get("schedule_complete") is not True
            or any(row.get("validation_score") is not None for row in history[:-1])
        ):
            raise ValueError(f"Invalid fixed joint stage budget: {directory}")
    elif completed != epochs or "execution" in artifact or "execution" in progress:
        raise ValueError(f"Incomplete or inconsistent pretrained stage: {directory}")
    steps = [positive_integer(row.get("steps"), "stage steps") for row in history]
    scored = [
        (number(row["validation_score"], "validation score"), index)
        for index, row in enumerate(history, 1)
        if row.get("validation_score") is not None
    ]
    if (
        identity != expected
        or artifact["config"] != configuration
        or progress["config"] != configuration
        or progress["identity"] != asdict(identity)
        or artifact["completed_epochs"] != completed
        or progress["best_epoch"] != best
        or any(row.get("epoch") != i for i, row in enumerate(history, 1))
        or any(a >= b for a, b in zip(steps, steps[1:]))
        or not scored
        or any(not isfinite(value) for value, _ in scored)
        or max(scored) != (artifact["best_validation_score"], best)
        or artifact.get("best_checkpoint") != checkpoint_name(best)
    ):
        raise ValueError(f"Incomplete or inconsistent pretrained stage: {directory}")
    selected = selected_epoch(artifact)
    if history[selected - 1].get("validation_score") is None:
        raise ValueError(f"Missing endpoint validation: {directory}")
    if epoch is not None:
        selected = positive_integer(epoch, "selected epoch")
    if selected > completed:
        raise ValueError(
            f"Epoch {selected} outside completed history (1..{completed}): {directory}"
        )
    checkpoint, digest, artifact_digest = stage_checkpoint(
        run, relative, run_identity, artifact, progress, report, selected
    )
    weights = read_stage_weights(
        checkpoint,
        identity,
        selected,
        steps[selected - 1],
        run_identity["world_size"],
        config["precision"],
        configuration,
    )
    frozen = FrozenStage(
        stage, str(checkpoint), digest, artifact_digest, identity, selected, completed
    )
    return LoadedStage(frozen, weights)


def inspect_segmentation_stages(
    run: Path, identity: dict[str, object], report: dict[str, object]
) -> tuple[FrozenStage, FrozenStage]:
    """Validate the same trained stages for independent delivery and later reuse."""
    current = identity["schema"] == SEGMENTATION_SCHEMA
    if current:
        execution = object_mapping(report.get("execution"), "segmentation execution")
        if (
            execution.get("validate_every") != identity["validate_every"]
            or report.get("progress_sha256") != file_hash(run / "T3_structure/progress.json")
            or report.get("artifact_sha256") != file_hash(run / "T3_structure/artifact.json")
            or report.get("predictions_sha256") != file_hash(run / "validation_predictions.jsonl")
        ):
            raise ValueError(f"Segmentation execution or validation evidence changed: {run}")
    elif identity["schema"] != "reference-segmentation-v1":
        raise ValueError(f"Unsupported segmentation workflow: {run}")
    return (
        load_stage(run, "T1_segmentation", identity, report).frozen,
        load_stage(run, "T3_structure", identity, report).frozen,
    )


def inspect_segmentation_source(run: Path, task: Path) -> SegmentationSource:
    """Keep the parent's identity intact; authorize weight reuse, never training resume."""
    run, task = run.resolve(), task.resolve()
    record = read_object(run / "run.json")
    identity = object_mapping(record["identity"], "segmentation run identity")
    configuration = object_mapping(identity["config"], "segmentation configuration")
    files = checked_data_files(task, identity)
    report = read_object(run / "verification.json")
    delivery = read_object(run / "delivery/verification.json")
    if (
        identity.get("schema") not in ("reference-segmentation-v1", SEGMENTATION_SCHEMA)
        or identity.get("recipe") != "B1"
        or Path(text_value(identity["task"], "source task")).resolve() != task
        or configuration["task"] != task.name
        or identity.get("data_files") != files
        or configuration["page_limits"] != {"source": None, "target": None, "validation": None}
        or report.get("passed") is not True
        or report.get("run_identity") != identity
        or report.get("source_sha256") != identity["source_sha256"]
        or delivery.get("passed") is not True
        or delivery.get("source_sha256") != identity["source_sha256"]
        or delivery.get("run_verification_sha256") != file_hash(run / "verification.json")
        or file_hash(run / "vocabulary.json") != files["vocabulary.json"]
    ):
        raise ValueError(
            f"Segmentation source is not a verified full-data B1 run for {task}: {run}"
        )
    t1, t3 = inspect_segmentation_stages(run, identity, report)
    if identity["schema"] == SEGMENTATION_SCHEMA and (
        delivery.get("schema") != SEGMENTATION_SCHEMA
        or delivery.get("decode") != identity.get("decode")
        or delivery.get("execution") != report.get("execution")
        or delivery.get("t1") != asdict(t1)
        or delivery.get("t3") != asdict(t3)
        or delivery.get("validation") != report.get("validation")
        or delivery.get("predictions_exact") is not True
        or delivery.get("metrics_exact") is not True
    ):
        raise ValueError(
            f"Segmentation delivery differs from recorded weights or evaluation: {run}"
        )
    return SegmentationSource(
        str(run),
        str(task),
        text_value(identity["source_sha256"], "training source"),
        text_value(record["git_revision"], "training revision"),
        file_hash(run / "run.json"),
        file_hash(run / "verification.json"),
        file_hash(run / "delivery/verification.json"),
        files,
        t1,
        t3,
    )


def inspect_recognition_source(run: Path, task: Path) -> RecognitionSource:
    """Validate full-data T2 from completed B1 or explicitly source-only training."""
    run, task = run.resolve(), task.resolve()
    record = read_object(run / "run.json")
    identity = object_mapping(record["identity"], "recognition run identity")
    source_only = identity.get("schema") == SOURCE_RECOGNITION_SCHEMA
    supervised = inspect_source_recognition_stage(run, task) if source_only else None
    configuration = object_mapping(identity["config"], "recognition configuration")
    files = checked_data_files(task, identity)
    report = read_object(run / "verification.json")
    delivery = read_object(run / "delivery/verification.json")
    if (
        (
            not source_only
            and (
                identity.get("schema")
                not in ("reference-recognition-v1", "reference-recognition-v2")
                or identity.get("recipe") != "B1"
            )
        )
        or Path(text_value(identity["task"], "source task")).resolve() != task
        or configuration["task"] != task.name
        or identity.get("data_files") != files
        or configuration["page_limits"] != {"source": None, "target": None, "validation": None}
        or report.get("passed") is not True
        or report.get("run_identity") != identity
        or report.get("source_sha256") != identity["source_sha256"]
        or delivery.get("passed") is not True
        or delivery.get("source_sha256") != identity["source_sha256"]
        or delivery.get("run_verification_sha256") != file_hash(run / "verification.json")
        or file_hash(run / "vocabulary.json") != files["vocabulary.json"]
        or (
            source_only
            and (
                delivery.get("schema") != SOURCE_RECOGNITION_SCHEMA
                or delivery.get("world_size") != identity["world_size"]
                or delivery.get("predictions_exact") is not True
                or delivery.get("metrics_exact") is not True
                or delivery.get("validation") != report["validation"]
                or delivery.get("source_predictions_sha256")
                != file_hash(run / "source_predictions.json")
            )
        )
    ):
        raise ValueError(
            f"Recognition source is not verified full-data B1 or source-only T2 for {task}: {run}"
        )
    stage = supervised or load_stage(run, "T2_recognition", identity, report).frozen
    return RecognitionSource(
        str(run),
        str(task),
        text_value(identity["source_sha256"], "training source"),
        text_value(record["git_revision"], "training revision"),
        file_hash(run / "run.json"),
        file_hash(run / "verification.json"),
        file_hash(run / "delivery/verification.json"),
        file_hash(run / "T2_recognition/progress.json"),
        files,
        stage,
    )


def inspect_source_recognition_stage(run: Path, task: Path) -> FrozenStage:
    """Validate completed source-only T2 before its independent delivery.

    Limited supervised smokes can be delivered, but only full-data runs can
    pass inspect_recognition_source and become B2 parents.
    """
    run, task = run.resolve(), task.resolve()
    identity = object_mapping(read_object(run / "run.json")["identity"], "source recognition")
    configuration = object_mapping(identity["config"], "source configuration")
    limits = object_mapping(configuration["page_limits"], "page limits")
    files = checked_data_files(task, identity)
    report = read_object(run / "verification.json")
    if (
        identity.get("schema") != SOURCE_RECOGNITION_SCHEMA
        or identity.get("supervision") != "source_characters_only"
        or identity.get("stages") != ["T2_recognition"]
        or "recipe" in identity
        or limits.keys() != {"source", "target", "validation"}
        or limits.get("target") is not None
        or any(
            value is not None and (type(value) is not int or value < 1) for value in limits.values()
        )
        or Path(text_value(identity["task"], "source task")).resolve() != task
        or configuration["task"] != task.name
        or identity.get("data_files") != files
        or report.get("passed") is not True
        or report.get("run_identity") != identity
        or report.get("source_sha256") != identity["source_sha256"]
        or report.get("source_predictions_sha256") != file_hash(run / "source_predictions.json")
        or file_hash(run / "vocabulary.json") != files["vocabulary.json"]
        or any(
            (run / stage).exists()
            for stage in (
                "T1_segmentation",
                "T3_structure",
                "T4_recognition",
                "T5_osr",
                "T6_recognition",
            )
        )
    ):
        raise ValueError(f"Source-only recognition lacks consistent completed T2 evidence: {run}")
    return load_stage(run, "T2_recognition", identity, report).frozen


def copy_stage_weights(stage: FrozenStage, destination: Path) -> None:
    """Copy one selected checkpoint without modifying its historical identity."""
    copy_checkpoint(
        Path(stage.checkpoint), stage.checkpoint_sha256, destination / (stage.stage + ".pt")
    )


def copy_checkpoint(source: Path, expected_digest: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        pending = output.with_suffix(".writing")
        shutil.copyfile(source, pending)
        if file_hash(pending) != expected_digest:
            raise ValueError(f"Source weights changed during copy: {source}")
        pending.replace(output)
    if file_hash(output) != expected_digest:
        raise ValueError(f"Frozen weight copy changed: {output}")


def inspect_completed_recognition_stage(run: Path, task: Path) -> FrozenStage:
    """Verify adapted T4 and its independent delivery, including limited pilots.

    This authorizes evaluation of a completed result. It does not authorize
    treating adapted T4 as source T2, or resuming a historical training run.
    """
    run, task = run.resolve(), task.resolve()
    identity = object_mapping(read_object(run / "run.json")["identity"], "recognition identity")
    configuration = object_mapping(identity["config"], "recognition configuration")
    limits = object_mapping(configuration["page_limits"], "page limits")
    if limits.keys() != {"source", "target", "validation"} or any(
        value is not None and (type(value) is not int or value < 1) for value in limits.values()
    ):
        raise ValueError(f"Invalid recognition page limits: {run}")
    files = checked_data_files(task, identity)
    report = read_object(run / "verification.json")
    delivery = read_object(run / "delivery/verification.json")
    recipe = identity.get("recipe")
    schema = identity.get("schema")
    if (
        recipe not in ("B1", "B2")
        or schema not in ("reference-recognition-v1", "reference-recognition-v2")
        or (recipe == "B2" and schema != "reference-recognition-v2")
        or Path(text_value(identity["task"], "task")).resolve() != task
        or configuration["task"] != task.name
        or identity.get("data_files") != files
        or report.get("passed") is not True
        or report.get("run_identity") != identity
        or report.get("source_sha256") != identity["source_sha256"]
        or delivery.get("passed") is not True
        or delivery.get("source_sha256") != identity["source_sha256"]
        or delivery.get("run_verification_sha256") != file_hash(run / "verification.json")
        or delivery.get("predictions_exact") is not True
        or delivery.get("metrics_exact") is not True
        or delivery.get("validation") != report["validation"]
        or file_hash(run / "vocabulary.json") != files["vocabulary.json"]
    ):
        raise ValueError(f"Recognition result lacks a consistent completed delivery: {run}")
    return load_stage(run, "T4_recognition", identity, report).frozen


def copy_frozen_weights(source: SegmentationWeights, destination: Path) -> None:
    """Make standalone byte-identical copies without changing any checkpoint field."""
    for stage in (source.t1, source.t3):
        copy_stage_weights(stage, destination)
