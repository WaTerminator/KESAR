"""Attribute segmentation and recognition changes on the same validation pages."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from kesar.artifacts.checkpoints import LAST_EPOCH
from kesar.artifacts.joint import JOINT_STAGES, JointRound, prediction_path
from kesar.artifacts.predictions import read_predictions, read_raw_predictions
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash
from kesar.data.manifests import read_pages, require_target_lines
from kesar.diagnostics.recognition_metrics import (
    TextPair,
    regroup_raw_characters,
    summarize_text_pairs,
)
from kesar.diagnostics.recognition_residuals import align_text, summarize_residuals
from kesar.evaluation import associate_lines, evaluate_page, evaluate_pages
from kesar.training.recipes import Recipe
from kesar.types import PagePrediction, PageRecord
from tools.analysis.compare_abm import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    EmptyDenominator,
    compare_counts,
    compare_rates,
    paired_samples,
)
from tools.analysis.joint_evidence import (
    JointArm,
    TrainingEvidence,
    common_task,
    initial_supervision,
    inspect_arm,
    require_equal_updates,
    require_scope_variant,
    stage_history,
)

Counts = dict[str, NDArray[np.float64]]
CONTRASTS = (
    ("b2_final", "b3_final"),
    ("b2_t5", "b3_t5"),
    ("parent", "b2_t5"),
    ("parent", "b3_t5"),
    ("parent", "b2_final"),
    ("parent", "b3_final"),
    ("b2_t5", "b2_final"),
    ("b3_t5", "b3_final"),
)
SCOPE_CONTRASTS = (
    ("b3_final", "restricted_final"),
    ("b2_final", "restricted_final"),
    ("b3_t5", "restricted_t5"),
    ("b2_t5", "restricted_t5"),
    ("parent", "restricted_t5"),
    ("parent", "restricted_final"),
    ("restricted_t5", "restricted_final"),
)


def page_counts(
    arm: JointArm,
    pair: str,
    references: tuple[PageRecord, ...],
    source_tokens: frozenset[str],
) -> Counts:
    path = prediction_path(arm.root, pair, arm.rounds[-1])
    predictions = read_predictions(path)
    raw_path = arm.root / "delivery" / f"{pair}_raw.jsonl"
    raw = read_raw_predictions(raw_path)
    all_lines: list[TextPair] = []
    rows: dict[str, list[tuple[float, int]]] = {
        "cer": [],
        "line_f1": [],
        "conditional_one_minus_ned": [],
        "nonempty_one_minus_ned": [],
        "empty_line_fraction": [],
        "seen_match_fraction": [],
        "unseen_match_fraction": [],
    }
    for page, prediction, characters in zip(references, predictions, raw, strict=True):
        complete = evaluate_page(page, prediction, 0.5)
        pairs = regroup_raw_characters(page, characters)
        all_lines.extend(pairs)
        conditioned = summarize_residuals(pairs, source_tokens)
        rows["cer"].append((complete.edits, complete.reference_characters))
        rows["line_f1"].append((2 * complete.matched, complete.predicted + complete.target))
        nonempty = summarize_text_pairs(tuple(row for row in pairs if row.prediction))
        rows["empty_line_fraction"].append((len(pairs) - nonempty.lines, len(pairs)))
        for key, metric in (
            ("conditional_one_minus_ned", conditioned.text_metrics),
            ("nonempty_one_minus_ned", nonempty),
        ):
            total = 0.0 if metric.one_minus_ned is None else metric.one_minus_ned * metric.lines
            rows[key].append((total, metric.lines))
        for key, subset in (
            ("seen_match_fraction", conditioned.source_seen),
            ("unseen_match_fraction", conditioned.source_unseen),
        ):
            rows[key].append((subset.matches, subset.reference_characters))
    if arm.replay[pair] != {
        "validation": evaluate_pages(references, predictions, 0.5),
        "conditional": asdict(summarize_residuals(tuple(all_lines), source_tokens)),
        "nonempty": asdict(summarize_text_pairs(tuple(row for row in all_lines if row.prediction))),
        "raw_sha256": file_hash(raw_path),
    }:
        raise ValueError(f"Rescored metrics differ from delivery: {arm.root}/{pair}")
    return {k: np.array(v, dtype=np.float64) for k, v in rows.items()}


def _matched_texts(
    page: PageRecord, t5: PagePrediction, final: PagePrediction
) -> tuple[tuple[TextPair, TextPair], ...]:
    """Match once per arm. Recognition refresh must preserve segmentation."""
    if page.page_id != t5.page_id or page.page_id != final.page_id:
        raise ValueError(f"Unexpected prediction order at {page.page_id}")
    targets = tuple(line for line in page.lines if line.ignore_reason is None)
    if len({line.line_id for line in targets}) != len(targets):
        raise ValueError(f"Duplicate reference line ID on {page.page_id}")
    if len(t5.lines) != len(final.lines):
        raise ValueError(f"T6 changed T5 line count on {page.page_id}")
    for left, right in zip(t5.lines, final.lines, strict=True):
        if left.polygon != right.polygon or left.boxes != right.boxes:
            raise ValueError(f"T6 changed T5 geometry on {page.page_id}")
        if len(left.boxes) != len(left.text) or len(right.boxes) != len(right.text):
            raise ValueError(f"Expected one character per box on {page.page_id}")
    pairs = associate_lines(
        tuple(line.polygon for line in t5.lines),
        tuple(line.polygon for line in targets),
        0.5,
    )
    return tuple(
        (
            TextPair(page.page_id, targets[j].line_id, targets[j].text, t5.lines[i].text),
            TextPair(page.page_id, targets[j].line_id, targets[j].text, final.lines[i].text),
        )
        for i, j in pairs
    )


def shared_line_counts(
    pages: tuple[PageRecord, ...], runs: dict[str, Path], last_round: JointRound
) -> dict[str, dict[str, int]]:
    """Measure within-line errors on the references detected by every selected T5."""
    matched: dict[str, dict[tuple[str, str], TextPair]] = {}
    for name, root in runs.items():
        before = read_predictions(prediction_path(root, last_round.segmentation, last_round))
        after = read_predictions(root / "validation_predictions.jsonl")
        initial: dict[tuple[str, str], TextPair] = {}
        refreshed: dict[tuple[str, str], TextPair] = {}
        for page, t5, final in zip(pages, before, after, strict=True):
            for left, right in _matched_texts(page, t5, final):
                key = page.page_id, left.line_id
                initial[key], refreshed[key] = left, right
        matched[f"{name}_t5"] = initial
        matched[f"{name}_final"] = refreshed
    shared = set.intersection(*(set(rows) for rows in matched.values()))
    return {
        name: _line_counts(tuple(rows[key] for key in shared)) for name, rows in matched.items()
    }


def _line_counts(lines: tuple[TextPair, ...]) -> dict[str, int]:
    edits = Counter(
        op.kind
        for line in lines
        for op in align_text(line.reference, line.prediction)
        if op.kind != "match"
    )
    return {
        "lines": len(lines),
        "reference_characters": sum(len(line.reference) for line in lines),
        "boxes": sum(len(line.prediction) for line in lines),
        "length_error": sum(abs(len(line.reference) - len(line.prediction)) for line in lines),
        "edits": edits.total(),
        "substitutions": edits["substitution"],
        "deletions": edits["deletion"],
        "insertions": edits["insertion"],
    }


def _point(counts: NDArray[np.float64]) -> float | None:
    numerator, denominator = counts.sum(axis=0)
    return float(numerator / denominator) if denominator else None


def paired_deltas(
    control: Counts, candidate: Counts, samples: NDArray[np.int64]
) -> dict[str, object]:
    comparisons: dict[str, object] = {}
    for metric, left in control.items():
        compare = (
            compare_rates if metric in ("line_f1", "nonempty_one_minus_ned") else compare_counts
        )
        try:
            comparisons[metric] = asdict(compare(left, candidate[metric], samples))
        except EmptyDenominator:
            if metric not in (
                "seen_match_fraction",
                "unseen_match_fraction",
                "nonempty_one_minus_ned",
            ):
                raise
            # Keep point estimates even when a subgroup is absent from some resamples.
            before, after = _point(left), _point(candidate[metric])
            comparisons[metric] = {
                "control": before,
                "candidate": after,
                "candidate_minus_control": after - before
                if before is not None and after is not None
                else None,
                "paired_page_percentile_95_interval": None,
                "unavailable": "empty denominator in a paired resample",
            }
    return comparisons


def validation_inputs(task: Path) -> tuple[tuple[PageRecord, ...], frozenset[str]]:
    pages = read_pages(task / "target_val.jsonl")
    require_target_lines(pages, "val")
    source_tokens = frozenset(
        c.token for p in read_pages(task / "source_train.jsonl") for c in p.characters
    )
    return pages, source_tokens


def comparison_metadata(
    task: Path, pages: tuple[PageRecord, ...], arms: dict[str, JointArm], script: Path
) -> dict[str, object]:
    reference = next(iter(arms.values()))
    return {
        "split": "target_val",
        "page_ids": [page.page_id for page in pages],
        "task": task.name,
        "decode": reference.identity["decode"],
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "unit": "page",
            "scope": "Fixed validation predictions. Training seed uncertainty is excluded.",
        },
        "evaluation_source_sha256": source_digest(),
        "analysis_sha256": {
            p.name: file_hash(p)
            for p in dict.fromkeys(
                (
                    Path(__file__),
                    script,
                    Path(__file__).with_name("compare_abm.py"),
                    Path(__file__).with_name("joint_evidence.py"),
                )
            )
        },
        "training_source_sha256": reference.identity["source_sha256"],
        "runs": {
            name: {
                "verification_sha256": arm.verification_sha256,
                "delivery_sha256": arm.delivery_sha256,
            }
            for name, arm in arms.items()
        },
    }


def compare_joint(
    control: Path, osr: Path, *, count_mismatch: Path | None = None
) -> dict[str, object]:
    b2, b3 = inspect_arm(control, Recipe.B2), inspect_arm(osr, Recipe.B3)
    task = common_task(b2, b3)
    training = TrainingEvidence.read(task)
    initial = initial_supervision(b2, b3, training.pages)
    candidates = {"B3": b3}
    if count_mismatch is None:
        contrasts: tuple[tuple[str, str], ...] = CONTRASTS
        design: dict[str, object] = {
            "schema": "paired-joint-validation-v1",
            "primary": "b3_final_minus_b2_final.cer",
            "osr_scope": b3.osr_scope,
            "initial_supervision": initial,
        }
    else:
        restricted = inspect_arm(count_mismatch, Recipe.B3)
        require_scope_variant(b3, restricted)
        candidates["restricted"] = restricted
        contrasts = CONTRASTS + SCOPE_CONTRASTS
        design = {
            "schema": "paired-joint-scope-validation-v1",
            "primary": "restricted_final_minus_b3_final.cer",
            "osr_scopes": {name: arm.osr_scope for name, arm in candidates.items()},
            "initial_supervision": {
                "B3": initial,
                "restricted": initial_supervision(b2, restricted, training.pages),
            },
        }

    history = {}
    for current in b2.rounds:
        for stage in JOINT_STAGES:
            baseline = stage_history(b2, stage, training, current)
            key = str(current.directory / stage)
            history[key] = {"B2": asdict(baseline)}
            for name, arm in candidates.items():
                candidate = stage_history(arm, stage, training, current)
                require_equal_updates(baseline, candidate)
                history[key][name] = asdict(candidate)
    final = b2.rounds[-1]
    if b2.identity.get("checkpoint_policy") == LAST_EPOCH:
        design["schema"] = (
            "paired-joint-scope-validation-v2" if count_mismatch else "paired-joint-validation-v2"
        )
        design["joint_rounds"] = final.total
        design["checkpoint_policy"] = LAST_EPOCH

    pages, source_tokens = validation_inputs(task)
    arms = {"B2": b2, **candidates}
    models = {"parent": (b2, "t3_t4")}
    for suffix, pair in (("t5", final.segmentation), ("final", final.recognition)):
        for name, arm in arms.items():
            models[f"{name.lower()}_{suffix}"] = (arm, pair)
    counts = {
        name: page_counts(arm, pair, pages, source_tokens) for name, (arm, pair) in models.items()
    }
    if count_mismatch is not None:
        design["shared_lines"] = shared_line_counts(
            pages, {name.lower(): arm.root for name, arm in arms.items()}, final
        )
    samples = paired_samples(len(pages))
    return {
        **design,
        **comparison_metadata(task, pages, arms, Path(__file__)),
        "history": history,
        "metrics": {name: arm.replay[pair] for name, (arm, pair) in models.items()},
        "contrasts": {
            f"{right}_minus_{left}": paired_deltas(counts[left], counts[right], samples)
            for left, right in contrasts
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True, help="B2 joint run with SKE refresh")
    parser.add_argument("--osr", type=Path, required=True, help="B3 joint run with OSR")
    parser.add_argument(
        "--count-mismatch",
        type=Path,
        help="Add a count_mismatch_v1 B3 to an all_lines_v1 B2/B3 comparison",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = json.dumps(
        compare_joint(args.control, args.osr, count_mismatch=args.count_mismatch),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(result + "\n")


if __name__ == "__main__":
    main()
