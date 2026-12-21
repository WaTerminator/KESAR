"""Inspect staged SKE provenance separately from scientific checkpoint selection.

The training plan and its retained stage artifact describe the actual budget;
the configuration continues to describe the original learning-rate schedule.
An explicit quality decision selects an EMA checkpoint for later reuse checks.
This module does not rank candidates or certify crop quality from numeric probes.
The recognition reuse verifier must still replay independently loaded predictions.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

from kesar.artifacts.checkpoints import (
    EMA_PARAMETERS,
    checkpoint_identity,
    positive_integer,
    read_checkpoint_identity,
    read_stage_weights,
)
from kesar.artifacts.serialization import (
    configuration_digest,
    file_hash,
    object_list,
    object_mapping,
    text_value,
)
from kesar.artifacts.weights import (
    FrozenStage,
    StagedExecution,
    StagedSegmentationSource,
    StagedSelection,
    inspect_segmentation_source,
    read_object,
)
from kesar.data.manifests import read_pages
from kesar.data.vocabulary import read_vocabulary

STAGED_SELECTION_SCHEMA = "staged-ske-selection-v1"
STAGED_SELECTION_POLICY = "single-character-quality-and-stability-v1"


@dataclass(frozen=True)
class StagedSegmentationRun:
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


def _verify_files(value: object, context: str) -> dict[str, str]:
    entries = object_mapping(value, context)
    if not entries:
        raise ValueError(f"{context}: expected at least one bound file")
    result: dict[str, str] = {}
    for filename, expected in entries.items():
        digest = text_value(expected, f"{context}: {filename}")
        if file_hash(Path(filename)) != digest:
            raise ValueError(f"{context}: file changed: {filename}")
        result[filename] = digest
    return result


def _task_files(task: Path, plan: dict[str, object]) -> dict[str, str]:
    files = {path.name: file_hash(path) for path in sorted(task.glob("*.json*"))}
    inputs = _verify_files(plan["input_sha256"], "Staged SKE training input")
    # Normalize both spellings; plans may retain a symlinked task directory.
    resolved = {str(Path(name).resolve()): digest for name, digest in inputs.items()}
    if not files or any(resolved.get(str(task / name)) != d for name, d in files.items()):
        raise ValueError(f"Staged SKE task files are not bound by its plan: {task}")
    target = read_pages(task / "target_train.jsonl")
    validation = read_pages(task / "target_val.jsonl")
    declared = [
        text_value(name, "Staged SKE target page")
        for name in object_list(plan["training_target_pages"], "Staged SKE target pages")
    ]
    if (
        not target
        or not validation
        or any(page.characters for page in target + validation)
        or sorted(declared) != sorted(page.page_id for page in target)
    ):
        raise ValueError("Staged SKE must cover all target training pages without character truth")
    return files


def _configuration_matches(saved: object, declared: object) -> bool:
    """Compare explicit fields; omitted defaults belong to the original source."""
    if isinstance(declared, dict):
        requested = object_mapping(declared, "Declared SKE configuration")
        actual = object_mapping(saved, "Saved SKE configuration")
        return all(
            key in actual and _configuration_matches(actual[key], value)
            for key, value in requested.items()
        )
    return saved == declared


def inspect_staged_segmentation_run(
    run: Path, task: Path, plan_path: Path, epoch: int
) -> StagedSegmentationRun:
    """Validate a retained candidate without accepting its scientific quality.

    Inspect only a completed execution block. A newer progress file than the
    stage artifact indicates active or interrupted training, not a deliverable.
    All parent files and original checkpoint bytes remain unchanged.
    """
    run, task, plan_path = run.resolve(), task.resolve(), plan_path.resolve()
    positive_integer(epoch, "Selected SKE epoch")
    plan = read_object(plan_path)
    record = read_object(run / "run.json")
    parent = object_mapping(record["identity"], "Staged SKE run identity")
    configuration = object_mapping(parent["config"], "Staged SKE configuration")
    arm = text_value(parent["arm"], "Staged SKE arm")
    paths = object_mapping(plan["configurations"], "Staged SKE configurations")
    config_path = Path(text_value(paths[arm], "Staged SKE configuration path"))
    if (
        plan.get("schema") != "restored-ske-short-budget-v1"
        or parent.get("schema") != "staged-ske-comparison-v1"
        or parent.get("plan_sha256") != file_hash(plan_path)
        or parent.get("source_sha256") != plan.get("source_sha256")
        or (Path(text_value(plan["output"], "Staged SKE output")) / arm).resolve() != run
        or Path(text_value(plan["task"], "Staged SKE task")).resolve() != task
        or not _configuration_matches(configuration, read_object(config_path))
        or object_mapping(plan["input_sha256"], "SKE inputs").get(str(config_path))
        != file_hash(config_path)
        or configuration.get("task") != task.name
        or configuration.get("page_limits") != {"source": None, "target": None, "validation": None}
    ):
        raise ValueError(f"Staged SKE run, plan and full-data configuration disagree: {run}")
    files = _task_files(task, plan)
    directory = run / "T3_structure"
    artifact = read_object(directory / "artifact.json")
    progress = read_object(directory / "progress.json")
    stage_config = object_mapping(configuration["structure"], "SKE stage configuration")
    execution = object_mapping(artifact["execution"], "SKE executed budget")
    completed = positive_integer(artifact["completed_epochs"], "Completed SKE epochs")
    schedule = positive_integer(stage_config["epochs"], "SKE schedule epochs")
    cadence = positive_integer(execution["validate_every"], "SKE validation interval")
    world_size = positive_integer(parent["world_size"], "SKE world size")
    precision = text_value(configuration["precision"], "SKE precision")
    identity = read_checkpoint_identity(artifact["identity"], "Staged SKE checkpoint")
    history = [
        object_mapping(row, "SKE history row")
        for row in object_list(progress["history"], "SKE history")
    ]
    steps = [positive_integer(row["steps"], "SKE steps") for row in history]
    epochs = [positive_integer(row["epoch"], "SKE history epoch") for row in history]
    data_hash = configuration_digest(
        {"data": plan["input_sha256"], "limits": configuration["page_limits"]}
    )
    expected = checkpoint_identity(
        "resnet50_unetpp",
        read_vocabulary(task / "vocabulary.json"),
        data_hash,
        identity.config_sha256,
    )
    if (
        identity != expected
        or artifact["config"] != stage_config
        or progress["config"] != stage_config
        or progress["identity"] != asdict(identity)
        or not 1 <= epoch <= completed <= schedule
        or len(history) != completed
        or execution["stop_after_epoch"] != completed
        or completed not in object_list(plan["execution_stops"], "SKE stops")
        or cadence != plan["validate_every"]
        or artifact.get("schedule_complete") is not (completed == schedule)
        or stage_config.get("parameter_averaging") != "submitted_parameter_ema_v1"
        or epochs != list(range(1, completed + 1))
        or any(steps[i] >= steps[i + 1] for i in range(len(steps) - 1))
    ):
        raise ValueError(f"Staged SKE execution is incomplete or inconsistent: {directory}")
    checkpoint = directory / f"epoch-{epoch:04d}.pt"
    read_stage_weights(
        checkpoint, identity, epoch, steps[epoch - 1], world_size, precision, stage_config
    )
    source_stage = Path(text_value(plan["t1_stage"], "SKE T1 source")).resolve()
    t1 = inspect_segmentation_source(source_stage.parent, task).t1
    if Path(t1.checkpoint).parent != source_stage:
        raise ValueError(f"Staged SKE T1 differs from its verified parent: {source_stage}")
    return StagedSegmentationRun(
        str(run),
        str(task),
        text_value(parent["source_sha256"], "SKE training source"),
        text_value(record["git_revision"], "SKE training revision"),
        file_hash(run / "run.json"),
        file_hash(plan_path),
        file_hash(directory / "progress.json"),
        files,
        t1,
        FrozenStage(
            "T3_structure",
            str(checkpoint),
            file_hash(checkpoint),
            file_hash(directory / "artifact.json"),
            identity,
            epoch,
            completed,
        ),
        StagedExecution(completed, schedule, cadence, world_size, precision),
    )


def inspect_staged_segmentation_source(
    run: Path, task: Path, evidence: Path
) -> StagedSegmentationSource:
    """Bind an explicit quality selection; prediction replay remains a separate gate."""
    record = read_object(evidence)
    if (
        record.get("schema") != STAGED_SELECTION_SCHEMA
        or record.get("policy") != STAGED_SELECTION_POLICY
        or record.get("decision") != "accept_for_abm_comparison"
        or record.get("inference_parameters") != EMA_PARAMETERS
        or record.get("character_truth_used_for_selection") is not False
        or not text_value(record.get("rationale"), "SKE quality rationale").strip()
    ):
        raise ValueError(f"Explicit SKE quality selection is required: {evidence}")
    plan = Path(text_value(record["plan"], "Selected SKE plan"))
    epoch = positive_integer(record["selected_epoch"], "Selected SKE epoch")
    source = inspect_staged_segmentation_run(run, task, plan, epoch)
    if (
        record.get("run_sha256") != source.run_sha256
        or record.get("plan_sha256") != source.plan_sha256
        or record.get("progress_sha256") != source.progress_sha256
        or record.get("completed_epochs") != source.execution.completed_epochs
        or record.get("checkpoint_sha256") != source.t3.checkpoint_sha256
        or record.get("data_files") != source.data_files
    ):
        raise ValueError(
            f"Staged SKE quality selection refers to changed training inputs: {evidence}"
        )
    _verify_files(record["quality_evidence"], "SKE quality evidence")
    return StagedSegmentationSource(
        source.directory,
        source.task,
        source.training_source_sha256,
        source.git_revision,
        source.run_sha256,
        source.plan_sha256,
        source.progress_sha256,
        source.data_files,
        source.t1,
        source.t3,
        source.execution,
        StagedSelection(
            str(evidence.resolve()), file_hash(evidence), STAGED_SELECTION_POLICY, EMA_PARAMETERS
        ),
    )
