"""Select completed T4 checkpoints without changing their training history."""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from kesar.artifacts.serialization import file_hash, number, object_list, object_mapping
from kesar.artifacts.weights import (
    FrozenStage,
    inspect_completed_recognition_stage,
    load_stage,
    read_object,
)
from kesar.data.manifests import read_pages

SELECTION_POLICY = "all_epochs_conditional_ned_then_cer_v1"


@dataclass(frozen=True)
class RecognitionCandidate:
    epoch: int
    checkpoint_sha256: str
    line_f1: float
    cer: float
    conditional_one_minus_ned: float


@dataclass(frozen=True)
class RecognitionSelection:
    stage: FrozenStage
    evidence: Path
    evidence_sha256: str
    predictions: Path
    validation: dict[str, object]
    conditional_validation: dict[str, object]
    file_sha256: dict[str, str]


def choose_recognition_candidate(
    candidates: tuple[RecognitionCandidate, ...], minimum_line_f1: float
) -> RecognitionCandidate:
    """Maximize all-reference conditional 1-NED; break ties by CER, then epoch."""
    if not candidates or not 0 <= minimum_line_f1 <= 1:
        raise ValueError("Selection needs candidates and a finite line-F1 floor in [0, 1]")
    if len({candidate.epoch for candidate in candidates}) != len(candidates):
        raise ValueError("Recognition candidate epochs must be unique")
    for candidate in candidates:
        if (
            type(candidate.epoch) is not int
            or candidate.epoch < 1
            or not 0 <= candidate.line_f1 <= 1
            or not 0 <= candidate.conditional_one_minus_ned <= 1
            or not isfinite(candidate.cer)
            or candidate.cer < 0
        ):
            raise ValueError(f"Invalid recognition candidate: {candidate}")
    eligible = tuple(candidate for candidate in candidates if candidate.line_f1 > minimum_line_f1)
    if not eligible:
        raise ValueError("No recognition candidate strictly exceeds the line-F1 floor")
    return max(
        eligible,
        key=lambda candidate: (
            candidate.conditional_one_minus_ned,
            -candidate.cer,
            -candidate.epoch,
        ),
    )


def inspect_retained_recognition_stage(run: Path, parent: FrozenStage, epoch: int) -> FrozenStage:
    """Bind an epoch to an already verified completed parent, never authorize resume."""
    if type(epoch) is not int or not 1 <= epoch <= parent.completed_epochs:
        raise ValueError(f"Epoch lies outside the completed recognition stage: {epoch}")
    directory = run / "T4_recognition"
    if (
        parent.stage != directory.name
        or file_hash(directory / "artifact.json") != parent.artifact_sha256
    ):
        raise ValueError(f"Completed recognition parent changed: {directory}")
    identity = object_mapping(read_object(run / "run.json")["identity"], "run identity")
    stage = load_stage(
        run, "T4_recognition", identity, read_object(run / "verification.json"), epoch=epoch
    ).frozen
    if stage.identity != parent.identity or stage.completed_epochs != parent.completed_epochs:
        raise ValueError(f"Retained recognition checkpoint disagrees with its parent: {directory}")
    return stage


def inspect_recognition_selection(run: Path, task: Path, evidence: Path) -> RecognitionSelection:
    """Validate a separate validation selection and its immutable candidate evidence."""
    run, task, evidence = run.resolve(), task.resolve(), evidence.resolve()
    parent = inspect_completed_recognition_stage(run, task)
    record = read_object(evidence)
    identity = object_mapping(read_object(run / "run.json")["identity"], "run identity")
    if (
        record.get("schema") != "recognition-checkpoint-selection-v1"
        or record.get("passed") is not True
        or record.get("policy") != SELECTION_POLICY
        or record.get("run") != str(run)
        or record.get("task") != str(task)
        or record.get("parent_stage") != asdict(parent)
        or record.get("parent_run_sha256") != file_hash(run / "run.json")
        or record.get("validation_split") != "val"
        or record.get("character_truth_used_for_selection") is not False
        or record.get("decode") != identity["decode"]
    ):
        raise ValueError(f"Recognition selection does not match its completed parent: {evidence}")
    files: dict[str, str] = {}
    for filename, digest in object_mapping(record["input_sha256"], "selection inputs").items():
        actual = file_hash(Path(filename))
        if actual != digest:
            raise ValueError(f"Recognition selection input changed: {filename}")
        files[filename] = actual
    required = (
        run / "run.json",
        run / "verification.json",
        run / "delivery/verification.json",
        run / "validation_predictions.jsonl",
        run / "vocabulary.json",
        run / "pretrained/T3_structure.pt",
        run / "T4_recognition/artifact.json",
        run / "T4_recognition/progress.json",
        evidence.parent / "plan.json",
        *sorted(task.glob("*.json*")),
    )
    if any(files.get(str(path)) != file_hash(path) for path in required):
        raise ValueError("Recognition selection must bind its complete parent and validation plan")
    plan = read_object(evidence.parent / "plan.json")
    for key in (
        "policy",
        "run",
        "task",
        "parent_stage",
        "parent_run_sha256",
        "source_sha256",
        "validation_split",
        "decode",
        "minimum_line_f1",
        "epochs",
        "pages",
    ):
        if plan.get(key) != record.get(key):
            raise ValueError(f"Recognition selection changed its frozen comparison plan: {key}")
    if plan.get("epochs") != list(range(1, parent.completed_epochs + 1)):
        raise ValueError("The frozen recognition plan must include all completed epochs")
    configuration = object_mapping(identity["config"], "run configuration")
    limits = object_mapping(configuration["page_limits"], "page limits")
    limit = limits["validation"]
    if limit is not None and type(limit) is not int:
        raise ValueError("Validation page limit must be an integer or null")
    pages = read_pages(task / "target_val.jsonl")[:limit]
    if (
        not pages
        or any(page.characters or not page.annotated for page in pages)
        or record["pages"] != [page.page_id for page in pages]
    ):
        raise ValueError(
            "Recognition selection must preserve its original line-only validation cohort"
        )
    line_count = sum(line.ignore_reason is None for page in pages for line in page.lines)
    character_count = sum(
        len(line.text) for page in pages for line in page.lines if line.ignore_reason is None
    )
    candidates: list[RecognitionCandidate] = []
    for item in object_list(record["candidates"], "recognition candidates"):
        value = object_mapping(item, "recognition candidate")
        epoch = value["epoch"]
        if type(epoch) is not int:
            raise ValueError("Recognition candidate epoch must be an integer")
        checkpoint = run / "T4_recognition" / f"epoch-{epoch:04d}.pt"
        digest = file_hash(checkpoint)
        if digest != value["checkpoint_sha256"] or files.get(str(checkpoint)) != digest:
            raise ValueError(f"Candidate checkpoint differs from selection evidence: {checkpoint}")
        metrics_path = evidence.parent / f"epoch-{epoch:04d}" / "metrics.json"
        if files.get(str(metrics_path)) != file_hash(metrics_path):
            raise ValueError(f"Candidate metric record is not bound: {metrics_path}")
        metrics = read_object(metrics_path)
        complete = object_mapping(metrics["complete_page"], "candidate complete-page metrics")
        conditional = object_mapping(
            metrics["conditional_all_raw_candidates"], "candidate raw metrics"
        )
        if (
            metrics.get("epoch") != epoch
            or metrics.get("checkpoint_sha256") != digest
            or metrics.get("deployment_training_cer_exact") is not True
            or complete.get("pages") != len(pages)
            or complete.get("target_lines") != line_count
            or conditional.get("lines") != line_count
            or conditional.get("reference_characters") != character_count
        ):
            raise ValueError(
                f"Candidate evidence omitted references or changed identity: {metrics_path}"
            )
        candidate = RecognitionCandidate(
            epoch,
            digest,
            number(value["line_f1"], "F1"),
            number(value["cer"], "CER"),
            number(value["conditional_one_minus_ned"], "1-NED"),
        )
        if (candidate.line_f1, candidate.cer, candidate.conditional_one_minus_ned) != (
            complete["f1"],
            complete["cer"],
            conditional["one_minus_ned"],
        ):
            raise ValueError(f"Candidate scores disagree with their saved metrics: {metrics_path}")
        candidates.append(candidate)
    if tuple(candidate.epoch for candidate in candidates) != tuple(
        range(1, parent.completed_epochs + 1)
    ):
        raise ValueError("Recognition selection must evaluate every completed epoch in order")
    selected = choose_recognition_candidate(
        tuple(candidates), number(record["minimum_line_f1"], "F1 floor")
    )
    if record["selected_epoch"] != selected.epoch:
        raise ValueError("Recorded recognition checkpoint differs from the declared objective")
    stage = inspect_retained_recognition_stage(run, parent, selected.epoch)
    directory = evidence.parent / f"epoch-{selected.epoch:04d}"
    predictions = directory / "predictions.jsonl"
    raw = directory / "raw_characters.jsonl"
    if files.get(str(predictions)) != file_hash(predictions) or files.get(str(raw)) != file_hash(
        raw
    ):
        raise ValueError(f"Selected predictions are not bound to selection evidence: {predictions}")
    metrics = read_object(directory / "metrics.json")
    files[str(evidence)] = file_hash(evidence)
    return RecognitionSelection(
        stage,
        evidence,
        files[str(evidence)],
        predictions,
        object_mapping(metrics["complete_page"], "selected validation"),
        object_mapping(
            metrics["conditional_all_raw_candidates"], "selected conditional validation"
        ),
        files,
    )
