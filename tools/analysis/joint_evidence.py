"""Bind paired comparisons to complete, independently replayed joint runs."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from kesar.artifacts.checkpoints import LAST_EPOCH
from kesar.artifacts.joint import JointRound, joint_stage_paths, prediction_path, recorded_rounds
from kesar.artifacts.pseudo import read_pseudo
from kesar.artifacts.serialization import (
    file_hash,
    number,
    object_list,
    object_mapping,
    positive_integer,
    text_value,
)
from kesar.artifacts.weights import (
    JOINT_SCHEMA,
    STAGE_KEYS,
    read_object,
    selected_epoch,
    stage_artifacts,
)
from kesar.data.manifests import read_pages, require_target_lines
from kesar.data.tasks import checked_data_files
from kesar.data.vocabulary import read_vocabulary
from kesar.inference.config import decode_from_record
from kesar.reasoning.local_osr import local_windows
from kesar.training.config import OSRScope, parse_reference_config
from kesar.training.recipes import (
    JointTeacher,
    Recipe,
    active_stages,
    recipe_plan,
    teacher_plan,
    teacher_record,
)
from kesar.training.teacher import teacher_decode
from kesar.types import PageRecord, PseudoLine


@dataclass(frozen=True)
class JointArm:
    root: Path
    identity: dict[str, object]
    recorded: dict[str, object]
    replay: dict[str, object]
    verification_sha256: str
    delivery_sha256: str

    @property
    def rounds(self) -> tuple[JointRound, ...]:
        return recorded_rounds(self.identity)

    @property
    def osr_scope(self) -> OSRScope:
        return parse_reference_config(
            object_mapping(self.identity["config"], "joint config")
        ).osr_scope


def inspect_arm(root: Path, recipe: Recipe | None = None) -> JointArm:
    """Check the training and delivery reports without following any parent paths."""
    identity = object_mapping(read_object(root / "run.json")["identity"], "joint identity")
    if recipe is None:
        recipe = Recipe(text_value(identity["recipe"], "joint recipe"))
    if recipe not in (Recipe.B2, Recipe.B3):
        raise ValueError(f"Expected a B2 or B3 joint run: {root}")
    rounds = recorded_rounds(identity)
    verification = root / "verification.json"
    delivery = root / "delivery/verification.json"
    report = read_object(verification)
    if "correctness_checks" in report:
        raise ValueError(f"Smoke runs cannot enter a full joint comparison: {root}")
    replay = read_object(delivery)
    digest = file_hash(verification)
    if (
        identity.get("schema") != JOINT_SCHEMA
        or identity.get("recipe") != recipe.value
        or report.get("recipe") != recipe.value
        or report.get("passed") is not True
        or report.get("run_identity") != identity
        or report.get("stage_artifacts") != stage_artifacts(root, joint_stage_paths(rounds))
        or report.get("source_sha256") != identity["source_sha256"]
        or replay.get("source_sha256") != identity["source_sha256"]
        or replay.get("run_verification_sha256") != digest
        or replay.get("passed") is not True
        or replay.get("metrics_exact") is not True
        or replay.get("predictions_exact") is not True
    ):
        raise ValueError(f"Expected a verified full {recipe.value} joint run and replay: {root}")
    config = parse_reference_config(object_mapping(identity["config"], "joint configuration"))
    plan = recipe_plan(recipe)
    stages = active_stages(
        config,
        positive_integer(identity["world_size"], "rank count"),
        {
            "joint_segmentation": plan.joint_stage,
            "refreshed_recognition": plan.recognition_stage,
        },
    )
    if (
        any(value is not None for value in asdict(config.page_limits).values())
        or stages != identity["active_stages"]
    ):
        raise ValueError(f"Joint comparison requires full pages and the declared teachers: {root}")
    recorded = object_mapping(report["comparisons"], "training pairs")
    independent = object_mapping(replay["comparisons"], "replayed pairs")
    pairs = {"t3_t4", *(r.segmentation for r in rounds), *(r.recognition for r in rounds)}
    if recorded.keys() != pairs or independent.keys() != pairs:
        raise ValueError("Joint report does not cover the planned validation pairs")
    for pair in pairs:
        prediction = prediction_path(root, pair, rounds[-1])
        raw = delivery.parent / f"{pair}_raw.jsonl"
        before = object_mapping(recorded[pair], pair)
        after = object_mapping(independent[pair], pair)
        if (
            before["validation"] != after["validation"]
            or before["predictions_sha256"] != file_hash(prediction)
            or after["raw_sha256"] != file_hash(raw)
        ):
            raise ValueError(f"Prediction evidence changed for {root}/{pair}")
    return JointArm(root, identity, recorded, independent, digest, file_hash(delivery))


def _same_baseline(left: JointArm, right: JointArm) -> bool:
    return (
        left.recorded["t3_t4"] == right.recorded["t3_t4"]
        and left.replay["t3_t4"] == right.replay["t3_t4"]
        and _recognition_teacher(left, left.rounds[0])["teacher_recognizer"]
        == _recognition_teacher(right, right.rounds[0])["teacher_recognizer"]
    )


def common_task(control: JointArm, osr: JointArm) -> Path:
    """Allow the recipe and its verified effective teachers to differ, and nothing else."""

    def settings(arm: JointArm) -> dict[str, object]:
        return {k: v for k, v in arm.identity.items() if k not in ("recipe", "active_stages")}

    if settings(control) != settings(osr) or not _same_baseline(control, osr):
        raise ValueError(
            "Joint arms must share the same parent, inputs, budget and baseline predictions"
        )
    return checked_task(control)


def checked_task(arm: JointArm) -> Path:
    task = Path(text_value(arm.identity["task"], "prepared task"))
    if checked_data_files(task, arm.identity) != arm.identity["data_files"]:
        raise ValueError(f"Joint task manifests changed: {task}")
    return task


def require_scope_variant(full: JointArm, restricted: JointArm) -> None:
    """The third run may differ from the verified full B3 only in OSR scope."""
    require_osr_pair(full, restricted, OSRScope.ALL_LINES, OSRScope.COUNT_MISMATCH)


def require_osr_pair(
    control: JointArm, candidate: JointArm, before: OSRScope, after: OSRScope
) -> None:
    """Match two inspected B3 runs, allowing exactly the specified scope change."""
    config = object_mapping(control.identity["config"], "joint configuration")
    expected = {
        **control.identity,
        "config": {**config, "osr_scope": after.value},
        # inspect_arm has checked each active teacher against its own configuration.
        "active_stages": candidate.identity["active_stages"],
    }
    if (
        control.identity["recipe"] != Recipe.B3
        or control.osr_scope != before
        or candidate.identity != expected
        or not _same_baseline(control, candidate)
    ):
        raise ValueError(
            f"Expected {before} and {after} B3 runs with the same "
            "source, settings and baseline predictions"
        )


def _recognition_teacher(arm: JointArm, current: JointRound) -> dict[str, object]:
    """The first T6 snapshot pairs this round's segmenter and the incoming recognizer."""
    first = read_object(arm.root / current.directory / "pseudo/T6/epoch-0001/artifact.json")
    return object_mapping(first["identity"], "initial T6 teacher")


@dataclass(frozen=True)
class TrainingEvidence:
    pages: tuple[PageRecord, ...]
    pages_sha256: str
    vocabulary: str
    lines: int
    eligible: int

    @classmethod
    def read(cls, task: Path) -> "TrainingEvidence":
        pages = read_pages(task / "target_train.jsonl")
        require_target_lines(pages, "train")
        digest = sha256(json.dumps([asdict(p) for p in pages], sort_keys=True).encode()).hexdigest()
        lines = sum(len(page.lines) for page in pages)
        eligible = sum(line.ignore_reason is None for page in pages for line in page.lines)
        return cls(pages, digest, read_vocabulary(task / "vocabulary.json").digest, lines, eligible)


def check_local_repair(
    before: PseudoLine, after: PseudoLine, targets: tuple[int, ...], max_fragments: int
) -> None:
    """Verify local window lengths and the original geometry of all untouched boxes."""
    prefix = "OSR local "
    if not after.detail.startswith(prefix):
        raise ValueError(f"Missing local OSR evidence: {after.line_id}")
    record = object_mapping(json.loads(after.detail[len(prefix) :]), "local OSR")
    values = object_list(record["predicted"], "anchor predictions")
    predicted = tuple(index for index in values if type(index) is int)
    if len(predicted) != len(values) or len(predicted) != len(before.boxes):
        raise ValueError(f"Invalid anchor predictions: {after.line_id}")
    windows = local_windows(predicted, targets, max_fragments)
    if record["windows"] != [list(w) for w in windows]:
        raise ValueError(f"Incorrect local OSR windows: {after.line_id}")
    if (before.geometry is None) != (after.geometry is None) or (
        before.geometry and after.geometry and before.geometry.direction != after.geometry.direction
    ):
        raise ValueError(f"Changed local OSR frame: {after.line_id}")

    def check_gap(left: slice, right: slice) -> None:
        if before.boxes[left] != after.boxes[right] or (
            before.geometry
            and after.geometry
            and before.geometry.quadrilaterals[left] != after.geometry.quadrilaterals[right]
        ):
            raise ValueError(f"Changed boxes outside local OSR windows: {after.line_id}")

    start = offset = 0
    for window in windows:
        check_gap(slice(start, window.box_start), slice(start + offset, window.box_start + offset))
        offset += (window.text_stop - window.text_start) - (window.box_stop - window.box_start)
        start = window.box_stop
    if len(after.boxes) != len(before.boxes) + offset:
        raise ValueError(f"Incorrect local OSR box count: {after.line_id}")
    check_gap(slice(start, None), slice(start + offset, None))


def initial_supervision(
    control: JointArm, osr: JointArm, pages: tuple[PageRecord, ...]
) -> dict[str, int]:
    """Only the first T5 epoch shares a frozen segmenter. Later trajectories may diverge."""
    snapshots = []
    teachers: list[str] = []
    for arm, mechanism in ((control, "ske_refresh"), (osr, "osr")):
        path = arm.root / arm.rounds[0].directory / "pseudo/T5/epoch-0001"
        record = read_object(path / "artifact.json")
        teacher = object_mapping(record["identity"], "initial teacher")
        teachers.append(text_value(teacher["teacher_segmenter"], "segmenter digest"))
        if (
            teacher["stage"] != mechanism
            or file_hash(path / "records.jsonl") != record["records_sha256"]
        ):
            raise ValueError(f"Initial T5 records changed: {path}")
        snapshots.append(read_pseudo(path / "records.jsonl"))
    if teachers[0] != teachers[1]:
        raise ValueError("The initial T5 segmenters differ")
    scope = osr.osr_scope
    local = scope == OSRScope.LCS_LOCAL
    vocabulary = read_vocabulary(osr.root / "vocabulary.json") if local else None
    accepted = changed = fewer = more = 0
    for page, before, after in zip(pages, *snapshots, strict=True):
        if (
            page.page_id != before.page_id
            or page.page_id != after.page_id
            or before.stage != "ske_refresh"
            or after.stage != "osr"
            or before.geometry_schema != after.geometry_schema
        ):
            raise ValueError(f"Initial T5 page order differs: {page.page_id}")
        for line, left, right in zip(page.lines, before.lines, after.lines, strict=True):
            if (
                line.line_id != left.line_id
                or line.line_id != right.line_id
                or left.status != right.status
                or left.supervision_weight != right.supervision_weight
                or left.polygon != line.polygon
                or right.polygon != line.polygon
                or left.characters
                or right.characters
                or (right.status != "accepted" and (left.boxes or right.boxes))
                or (not local and right.status == "accepted" and len(right.boxes) != len(line.text))
            ):
                raise ValueError(f"Unpaired T5 supervision: {page.page_id}/{line.line_id}")
            if right.status == "accepted":
                recut = (left.boxes, left.geometry) != (right.boxes, right.geometry)
                if vocabulary is not None:
                    check_local_repair(
                        left, right, vocabulary.encode(line.text), JointTeacher.max_fragments
                    )
                if scope == OSRScope.COUNT_MISMATCH and len(left.boxes) == len(line.text) and recut:
                    raise ValueError(f"Equal-count T5 line changed: {page.page_id}/{line.line_id}")
                accepted += 1
                changed += int(recut)
                fewer += int(len(left.boxes) > len(right.boxes))
                more += int(len(left.boxes) < len(right.boxes))
    return {
        "accepted_lines": accepted,
        "changed_lines": changed,
        "fewer_boxes": fewer,
        "more_boxes": more,
    }


@dataclass(frozen=True)
class StageHistory:
    selected_epoch: int
    epochs: tuple[dict[str, object], ...]


def stage_history(
    arm: JointArm, stage: str, training: TrainingEvidence, current: JointRound
) -> StageHistory:
    root = arm.root / current.directory
    path = root / stage
    progress = read_object(path / "progress.json")
    artifact = read_object(path / "artifact.json")
    config = object_mapping(arm.identity["config"], "joint config")
    plan = recipe_plan(Recipe(text_value(arm.identity["recipe"], "recipe")))
    mechanism = plan.joint_stage if stage == "T5_osr" else plan.recognition_stage
    policy = teacher_plan(mechanism, parse_reference_config(config))
    decode = decode_from_record(object_mapping(arm.identity["decode"], "decode"), str(arm.root))
    teacher_fields = {
        **teacher_record(policy),
        "decode": teacher_decode(policy, decode),
        "pages_sha256": training.pages_sha256,
        "vocabulary": training.vocabulary,
        "source_sha256": arm.identity["source_sha256"],
    }
    first = _recognition_teacher(arm, current)
    fixed = arm.identity.get("checkpoint_policy") == LAST_EPOCH
    if fixed:
        previous = "t3_t4" if current.index == 1 else arm.rounds[current.index - 2].recognition
        incoming = object_mapping(arm.recorded[previous], previous)
        segmented = object_mapping(arm.recorded[current.segmentation], current.segmentation)
        refreshed = object_mapping(arm.recorded[current.recognition], current.recognition)
        if (
            first["teacher_recognizer"] != incoming["recognizer_sha256"]
            or first["teacher_recognizer"] != segmented["recognizer_sha256"]
            or first["teacher_segmenter"] != segmented["segmenter_sha256"]
            or first["teacher_segmenter"] != refreshed["segmenter_sha256"]
        ):
            raise ValueError(f"Incorrect model handoff at {root}")
    if stage == "T5_osr":
        teacher_fields["teacher_recognizer"] = (
            text_value(first["teacher_recognizer"], "frozen recognizer")
            if mechanism == "osr"
            else None
        )
    else:
        teacher_fields["teacher_segmenter"] = text_value(first["teacher_segmenter"], "frozen T5")
    expected = object_mapping(config[STAGE_KEYS[stage]], stage)
    history = object_list(progress["history"], stage)
    if (
        artifact["progress_sha256"] != file_hash(path / "progress.json")
        or artifact["config"] != expected
        or progress["config"] != expected
        or len(history) != expected["epochs"]
        or progress["selection_metric"] != "negative_end_to_end_cer"
    ):
        raise ValueError(f"Stage history changed: {path}")
    rows: list[dict[str, object]] = []
    for index, item in enumerate(history, 1):
        row = object_mapping(item, "epoch")
        directory = root / "pseudo" / stage[:2] / f"epoch-{index:04d}"
        metadata = read_object(directory / "artifact.json")
        teacher = object_mapping(metadata["identity"], "pseudo teacher")
        statuses = {
            k: positive_integer(v, k)
            for k, v in object_mapping(metadata["statuses"], "line counts").items()
        }
        if (
            row["epoch"] != index
            or (
                fixed
                and stage == "T5_osr"
                and index == 1
                and teacher["teacher_segmenter"] != incoming["segmenter_sha256"]
            )
            or teacher["epoch"] != index
            or teacher.get("osr_scope") != teacher_fields.get("osr_scope")
            or any(
                key not in teacher or teacher[key] != value for key, value in teacher_fields.items()
            )
            or "accepted" not in statuses
            or sum(statuses.values()) != training.lines
            or statuses.get("ignored_annotation", 0) != training.lines - training.eligible
        ):
            raise ValueError(f"Pseudo epoch mismatch: {directory}")
        coverage = {}
        if stage == "T6_recognition":
            coverage = read_object(directory / "recognition_coverage.json")
            count = positive_integer(coverage["accepted_characters"], "accepted crops")
            if (
                count != metadata["characters"]
                or count != coverage["characters"]
                or coverage["target_repeat_factor"]
                != number(row["target_draws"], "target draws") / count
                or any(coverage[k] != row[k] for k in ("source_draws", "target_draws"))
            ):
                raise ValueError(f"Recognition draw counts changed: {directory}")
        rows.append(
            {
                **row,
                "statuses": statuses,
                "accepted_fraction": statuses["accepted"] / training.eligible,
                "pseudo_seconds": metadata["elapsed_seconds"],
                "coverage": coverage,
            }
        )
    selected = selected_epoch(artifact)
    pair = current.segmentation if stage == "T5_osr" else current.recognition
    validation = object_mapping(object_mapping(arm.recorded[pair], pair)["validation"], "metrics")
    scores = [
        (number(r["validation_score"], "validation"), n)
        for n, r in enumerate(rows, 1)
        if r["validation_score"] is not None
    ]
    endpoint = (-number(validation["cer"], "CER"), selected)
    if (
        artifact.get("checkpoint_policy") != arm.identity.get("checkpoint_policy")
        or (fixed and (selected != len(rows) or scores != [endpoint]))
        or (not fixed and (len(scores) != len(rows) or max(scores) != endpoint))
    ):
        raise ValueError(f"Selected CER disagrees with stage history: {path}")
    return StageHistory(selected, tuple(rows))


def require_equal_updates(control: StageHistory, osr: StageHistory) -> None:
    fields = ("epoch", "steps", "source_draws", "target_draws", "learning_rate")
    for left, right in zip(control.epochs, osr.epochs, strict=True):
        if any(left[key] != right[key] for key in fields):
            raise ValueError("Update counts, learning rates or source/target budgets differ")
