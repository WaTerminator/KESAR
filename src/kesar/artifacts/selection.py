"""Select a retained SKE checkpoint using line-level validation evidence."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from kesar.artifacts.serialization import file_hash, number, object_list, object_mapping, text_value
from kesar.artifacts.weights import (
    CheckpointSelection,
    FrozenStage,
    SegmentationSource,
    inspect_recognition_source,
    inspect_segmentation_source,
    load_stage,
    read_object,
)

SELECTION_POLICY = "line_f1_floor_then_frozen_t2_anchors_v1"
EXPLICIT_EPOCH_POLICY = "explicit_epoch_v1"


def _retained_stage(source: SegmentationSource, epoch: int) -> FrozenStage:
    run = Path(source.directory)
    parent = object_mapping(read_object(run / "run.json")["identity"], "parent")
    stage = load_stage(
        run, "T3_structure", parent, read_object(run / "verification.json"), epoch=epoch
    ).frozen
    if stage.artifact_sha256 != source.t3.artifact_sha256 or stage.identity != source.t3.identity:
        raise ValueError(f"Selected SKE parent changed: {run}")
    return stage


def inspect_epoch_segmentation_source(run: Path, task: Path, epoch: int) -> SegmentationSource:
    """Select an explicit epoch from a verified completed segmentation run."""
    source = inspect_segmentation_source(run, task)
    progress_path = (Path(source.directory) / "T3_structure/progress.json").resolve()
    return replace(
        source,
        t3=_retained_stage(source, epoch),
        selection=CheckpointSelection(
            str(progress_path),
            file_hash(progress_path),
            EXPLICIT_EPOCH_POLICY,
            source.t3.best_epoch,
        ),
    )


@dataclass(frozen=True)
class SegmentationCandidate:
    epoch: int
    checkpoint_sha256: str
    line_f1: float
    known_anchors: int


def select_candidate(
    candidates: tuple[SegmentationCandidate, ...], minimum_line_f1: float
) -> SegmentationCandidate:
    """Maximize source-known LCS anchors after satisfying the line F1 floor."""
    if not 0 <= minimum_line_f1 <= 1 or not candidates:
        raise ValueError("Checkpoint selection requires candidates and an F1 floor in [0, 1]")
    if len({candidate.epoch for candidate in candidates}) != len(candidates):
        raise ValueError("Checkpoint candidate epochs must be unique")
    if any(
        candidate.epoch < 1 or not 0 <= candidate.line_f1 <= 1 or candidate.known_anchors < 0
        for candidate in candidates
    ):
        raise ValueError("Invalid candidate epoch, F1 or known-anchor count")
    eligible = tuple(c for c in candidates if c.line_f1 >= minimum_line_f1)
    if not eligible:
        raise ValueError("No checkpoint satisfies the declared line F1 floor")
    return max(eligible, key=lambda c: (c.known_anchors, c.line_f1, -c.epoch))


def inspect_selected_segmentation_source(
    run: Path, task: Path, evidence: Path
) -> SegmentationSource:
    """Verify alternate selection without rewriting the completed parent's best epoch.

    The original full-run/delivery checks still apply. The selected checkpoint
    must have the same model/data identity and agree with its recorded epoch,
    step, precision and world size. Evidence binds the candidate comparison,
    original T2 reference, prepared data and checkpoint content hashes.
    """
    source = inspect_segmentation_source(run, task)
    record = read_object(evidence)
    if (
        record.get("schema") != "ske-checkpoint-selection-v1"
        or record.get("policy") != SELECTION_POLICY
        or record.get("parent_run_sha256") != source.run_sha256
        or record.get("data_files") != source.data_files
        or record.get("validation_split") != "target_val"
        or record.get("character_truth_used_for_selection") is not False
    ):
        raise ValueError(f"SKE selection evidence does not match the verified source: {evidence}")
    recognizer = object_mapping(record["recognition_source"], "selection T2 source")
    verified_recognizer = inspect_recognition_source(
        Path(text_value(recognizer["directory"], "T2 parent directory")), task
    )
    if recognizer != asdict(verified_recognizer):
        raise ValueError(f"Selection's verified T2 source changed: {evidence}")
    reference_count = record["known_reference_characters"]
    if type(reference_count) is not int or reference_count < 1:
        raise ValueError(f"Selection requires a positive known reference count: {evidence}")
    candidates: list[SegmentationCandidate] = []
    for item in object_list(record["candidates"], "selection candidates"):
        value = object_mapping(item, "selection candidate")
        epoch = value["epoch"]
        anchors = value["known_anchors"]
        if (
            type(epoch) is not int
            or type(anchors) is not int
            or not 0 <= anchors <= reference_count
        ):
            raise ValueError(f"Invalid selection epoch/anchor count: {evidence}")
        candidate = SegmentationCandidate(
            epoch, str(value["checkpoint_sha256"]), number(value["line_f1"], "line F1"), anchors
        )
        path = Path(source.directory) / "T3_structure" / f"epoch-{epoch:04d}.pt"
        if file_hash(path) != candidate.checkpoint_sha256:
            raise ValueError(f"Selection candidate checkpoint changed: {path}")
        candidates.append(candidate)
    selected = select_candidate(
        tuple(candidates), number(record["minimum_line_f1"], "minimum line F1")
    )
    if selected.epoch != record["selected_epoch"]:
        raise ValueError(f"Recorded checkpoint differs from the selection objective: {evidence}")
    return replace(
        source,
        t3=_retained_stage(source, selected.epoch),
        selection=CheckpointSelection(
            str(evidence.resolve()), file_hash(evidence), SELECTION_POLICY, source.t3.best_epoch
        ),
    )
