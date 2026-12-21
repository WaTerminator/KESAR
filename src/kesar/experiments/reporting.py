"""Summarize persisted run artifacts and stage-level evaluation evidence."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from shapely.geometry import Polygon as ShapelyPolygon

from kesar.artifacts.joint import JOINT_STAGES, joint_stage_paths, recorded_rounds
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.pseudo import read_pseudo
from kesar.artifacts.serialization import (
    file_hash,
    number,
    object_list,
    object_mapping,
    positive_integer,
    text_value,
)
from kesar.artifacts.weights import JOINT_SCHEMA, read_object, selected_epoch, stage_checkpoint
from kesar.data.manifests import read_pages, read_polygon
from kesar.evaluation import associate_lines, edit_distance, evaluate_pages
from kesar.types import LinePrediction, PagePrediction, PageRecord


@dataclass(frozen=True)
class PseudoSummary:
    artifact: str
    mechanism: str
    pages: int
    eligible_lines: int
    accepted_lines: int
    eligible_reference_characters: int
    accepted_reference_characters: int
    boxes: int
    recognition_labels: int
    direct_labels: int
    propagated_labels: int
    statuses: dict[str, int]


def validation_breakdown(
    path: Path, references: tuple[PageRecord, ...], metrics: object
) -> dict[str, int]:
    predictions: list[PagePrediction] = []
    for raw in path.read_text().splitlines():
        item = object_mapping(json.loads(raw), "page prediction")
        lines: list[LinePrediction] = []
        for value in object_list(item["lines"], "predicted lines"):
            record = object_mapping(value, "line prediction")
            lines.append(
                LinePrediction(
                    read_polygon(record["polygon"]), (), text_value(record["text"], "text"), ()
                )
            )
        predictions.append(PagePrediction(text_value(item["page_id"], "page ID"), tuple(lines)))
    recomputed = evaluate_pages(references, tuple(predictions), 0.5)
    if recomputed != metrics:
        raise ValueError(f"Stored predictions do not reproduce verification metrics: {path}")
    by_id = {page.page_id: page for page in predictions}
    matched_edits = missing_characters = extra_characters = 0
    for page in references:
        predicted = by_id[page.page_id].lines
        truth = tuple(line for line in page.lines if line.ignore_reason is None)
        ignored = tuple(
            ShapelyPolygon(line.polygon) for line in page.lines if line.ignore_reason is not None
        )
        pairs = associate_lines(
            tuple(line.polygon for line in predicted), tuple(line.polygon for line in truth), 0.5
        )
        matched_edits += sum(edit_distance(predicted[i].text, truth[j].text) for i, j in pairs)
        matched_predictions = {i for i, _ in pairs}
        matched_targets = {j for _, j in pairs}
        missing_characters += sum(
            len(line.text) for j, line in enumerate(truth) if j not in matched_targets
        )
        for i, line in enumerate(predicted):
            if i in matched_predictions:
                continue
            shape = ShapelyPolygon(line.polygon)
            if not any(shape.intersection(area).area / shape.area >= 0.5 for area in ignored):
                extra_characters += len(line.text)
    if matched_edits + missing_characters + extra_characters != recomputed["edits"]:
        raise ValueError("CER component accounting does not sum to the complete-page edit count")
    return {
        "matched_line_edits": matched_edits,
        "missed_line_reference_characters": missing_characters,
        "unmatched_prediction_characters": extra_characters,
    }


def pseudo_summary(directory: Path, references: tuple[PageRecord, ...]) -> PseudoSummary:
    metadata = object_mapping(
        json.loads((directory / "artifact.json").read_text()), "pseudo artifact"
    )
    if metadata["records_sha256"] != file_hash(directory / "records.jsonl"):
        raise ValueError(f"Pseudo records changed after generation: {directory}")
    pages = read_pseudo(directory / "records.jsonl")
    reference_by_id = {page.page_id: page for page in references}
    if len({page.page_id for page in pages}) != len(pages) or {
        page.page_id for page in pages
    } != set(reference_by_id):
        raise ValueError(f"Pseudo snapshot must contain every training page once: {directory}")
    statuses: Counter[str] = Counter()
    eligible = accepted = reference_characters = accepted_characters = boxes = labels = direct = (
        propagated
    ) = 0
    stage = text_value(object_mapping(metadata["identity"], "pseudo identity")["stage"], "stage")
    for page in pages:
        truth = {line.line_id: line for line in reference_by_id[page.page_id].lines}
        if (
            page.stage != stage
            or len({line.line_id for line in page.lines}) != len(page.lines)
            or {line.line_id for line in page.lines} != set(truth)
        ):
            raise ValueError(f"Pseudo stage or line IDs disagree with annotations: {page.page_id}")
        for line in page.lines:
            reference = truth[line.line_id]
            statuses[line.status] += 1
            if reference.ignore_reason is None:
                eligible += 1
                reference_characters += len(reference.text)
            elif line.status != "ignored_annotation":
                raise ValueError(
                    f"Ignored annotation became training supervision: {page.page_id}/{line.line_id}"
                )
            if line.status == "accepted":
                accepted += 1
                accepted_characters += len(reference.text)
            boxes += len(line.boxes)
            labels += len(line.characters)
            direct += line.direct_matches
            propagated += line.propagated_matches
    if direct + propagated != labels or (stage == "direct" and propagated):
        raise ValueError(
            f"Recognition supervision accounting differs from the mechanism: {directory}"
        )
    return PseudoSummary(
        directory.name,
        stage,
        len(pages),
        eligible,
        accepted,
        reference_characters,
        accepted_characters,
        boxes,
        labels,
        direct,
        propagated,
        dict(statuses),
    )


PREFIX = ("T1_segmentation", "T2_recognition", "T3_structure", "T4_abm")


@dataclass(frozen=True)
class StageSummary:
    updates: dict[str, int]
    checkpoints: dict[str, str]
    coverage: list[PseudoSummary]


def _current_stages(
    run: Path,
    identity: dict[str, object],
    verification: dict[str, object],
    targets: tuple[PageRecord, ...],
) -> StageSummary:
    """Summarize the supervision used at the delivered epoch of each weak stage."""
    if verification["run_identity"] != identity:
        raise ValueError(f"Verification and run inputs disagree: {run}")
    stages = joint_stage_paths(recorded_rounds(identity))
    if identity["schema"] == "reference-v1":
        stages = PREFIX + stages
    updates: dict[str, int] = {}
    checkpoints: dict[str, str] = {}
    coverage: list[PseudoSummary] = []
    for stage in stages:
        directory = run / stage
        artifact = read_object(directory / "artifact.json")
        progress = read_object(directory / "progress.json")
        history = object_list(progress["history"], stage)
        epoch = selected_epoch(artifact)
        if (
            len(history) != artifact["completed_epochs"]
            or not 1 <= epoch <= len(history)
            or artifact.get("checkpoint_policy") != identity.get("checkpoint_policy")
        ):
            raise ValueError(f"Invalid delivered epoch: {directory}")
        _, digest, _ = stage_checkpoint(
            run, stage, identity, artifact, progress, verification, epoch
        )
        checkpoints[stage] = digest
        updates[stage] = positive_integer(object_mapping(history[-1], stage)["steps"], "steps")
        if directory.name in (*PREFIX[2:], *JOINT_STAGES):
            snapshot = directory.parent / "pseudo" / directory.name[:2] / f"epoch-{epoch:04d}"
            evidence = pseudo_summary(snapshot, targets)
            coverage.append(replace(evidence, artifact=str(snapshot.relative_to(run))))
    return StageSummary(updates, checkpoints, coverage)


def _legacy_stages(run: Path, targets: tuple[PageRecord, ...]) -> StageSummary:
    coverage = [
        pseudo_summary(run / name, targets)
        for name in ("pseudo_ske", "pseudo_abm", "pseudo_osr", "pseudo_abm_after_osr")
    ]
    updates: dict[str, int] = {}
    checkpoints: dict[str, str] = {}
    for stage in PREFIX + JOINT_STAGES:
        history = object_list(json.loads((run / stage / "metrics.json").read_text()), "metrics")
        if not history:
            raise ValueError(f"Missing completed updates: {run / stage}")
        updates[stage] = int(number(object_mapping(history[-1], "epoch")["steps"], "steps"))
        checkpoints[stage] = file_hash(run / stage / "best.pt")
    return StageSummary(updates, checkpoints, coverage)


def summarize(run: Path) -> dict[str, object]:
    recorded = object_mapping(json.loads((run / "run.json").read_text()), "run")
    identity = object_mapping(recorded["identity"], "run identity")
    config = object_mapping(identity["config"], "config")
    task = Path(text_value(identity["task"], "task"))
    data_files = object_mapping(identity["data_files"], "data files")
    for name in ("source_train.jsonl", "target_train.jsonl", "target_val.jsonl", "vocabulary.json"):
        if file_hash(task / name) != data_files[name]:
            raise ValueError(f"Task changed after training: {task / name}")
    current = identity.get("schema") in ("reference-v1", JOINT_SCHEMA)
    limits = object_mapping(config["page_limits"], "page limits") if current else config

    def limit(key: str) -> int | None:
        value = limits[key if current else f"{key}_pages"]
        return None if value is None else positive_integer(value, f"{key} pages")

    sources = read_pages(task / "source_train.jsonl")[: limit("source")]
    targets = read_pages(task / "target_train.jsonl")[: limit("target")]
    if any(page.characters for page in targets):
        raise ValueError("Coverage reports must not read target character truth")
    supervised_tokens = {character.token for page in sources for character in page.characters}
    occurrences = Counter(
        token
        for page in targets
        for line in page.lines
        if line.ignore_reason is None
        for token in line.text
    )
    unsupported = {
        token: count for token, count in occurrences.items() if token not in supervised_tokens
    }
    verification = read_object(run / "verification.json")
    if verification["source_sha256"] != identity["source_sha256"]:
        raise ValueError("Verification source differs from the run identity")
    stages = (
        _current_stages(run, identity, verification, targets)
        if current
        else _legacy_stages(run, targets)
    )
    inherited = 0
    if (run / "pretrained.json").exists():
        prefix: tuple[str, ...] = PREFIX[:2]
        if current:
            imported = object_list(read_object(run / "pretrained.json")["stages"], "stages")
            prefix = tuple(text_value(name, "inherited stage") for name in imported)
        inherited = sum(stages.updates[name] for name in prefix)
    breakdown = validation_breakdown(
        run / "validation_predictions.jsonl",
        read_pages(task / "target_val.jsonl")[: limit("validation")],
        verification["validation"],
    )
    return {
        "run": str(run.resolve()),
        "git_revision": recorded["git_revision"],
        "source_sha256": identity["source_sha256"],
        "config": config,
        "recipe": verification.get("recipe", "B3"),
        "engineering_gate_passed": verification["passed"],
        "verification_sha256": file_hash(run / "verification.json"),
        "evaluation_source_sha256": source_digest(),
        "report_script_sha256": file_hash(Path(__file__)),
        "validation": verification["validation"],
        "validation_error_breakdown": breakdown,
        "data_files": data_files,
        "predictions_sha256": file_hash(run / "validation_predictions.jsonl"),
        "stage_completed_updates": stages.updates,
        "checkpoint_sha256": stages.checkpoints,
        "inherited_prefix_updates": inherited,
        "new_completed_updates": sum(stages.updates.values()) - inherited,
        "pseudo": [asdict(summary) for summary in stages.coverage],
        "source_supervision": {
            "classes": len(supervised_tokens),
            "target_train_classes": len(occurrences),
            "target_train_classes_without_source_examples": len(unsupported),
            "target_train_characters": sum(occurrences.values()),
            "target_train_characters_without_source_examples": sum(unsupported.values()),
        },
        "interpretation": "Coverage counts are not pseudo-label accuracy. Update counts exclude replayed work after interruptions. Validation metrics are not held-out test results.",
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = summarize(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                "report": str(args.output),
                "validation": result["validation"],
                "new_completed_updates": result["new_completed_updates"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
