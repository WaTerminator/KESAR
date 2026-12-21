"""Decompose saved validation text errors by full-source character coverage.

Edit paths prefer a diagonal predecessor, then deletion, then insertion on
ties, matching the historical residual audit. These text alignments do not
establish spatial character accuracy. Insertions have no reference token and
are reported separately; missing reference lines remain in the denominator.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from kesar.artifacts.predictions import read_predictions, read_raw_predictions
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, number, object_mapping, write_json
from kesar.data.manifests import read_pages
from kesar.diagnostics.recognition_metrics import (
    TextMetrics,
    TextPair,
    audit_predictions,
    regroup_raw_characters,
    summarize_text_pairs,
)
from kesar.evaluation import associate_lines, edit_distance
from kesar.types import PageCharacterPrediction, PagePrediction, PageRecord

EditKind = Literal["match", "substitution", "deletion", "insertion"]


@dataclass(frozen=True)
class EditOperation:
    kind: EditKind
    reference_token: str
    predicted_token: str


@dataclass(frozen=True)
class ReferenceTokenCounts:
    reference_characters: int
    matches: int
    substitutions: int
    deletions: int
    match_fraction: float | None


@dataclass(frozen=True)
class InsertedTokenCounts:
    source_seen: int
    source_unseen: int


@dataclass(frozen=True)
class ResidualSummary:
    text_metrics: TextMetrics
    source_seen: ReferenceTokenCounts
    source_unseen: ReferenceTokenCounts
    inserted_tokens: InsertedTokenCounts


@dataclass(frozen=True)
class RecognitionResidualAudit:
    deployment_reference_lines_with_misses: ResidualSummary
    deployment_extra_prediction_edits: int
    conditional_all_raw_candidates: ResidualSummary


def align_text(reference: str, prediction: str) -> tuple[EditOperation, ...]:
    """Return one deterministic minimum-edit path without normalizing Unicode."""
    costs = [[0] * (len(prediction) + 1) for _ in range(len(reference) + 1)]
    for i in range(len(reference) + 1):
        costs[i][0] = i
    for j in range(len(prediction) + 1):
        costs[0][j] = j
    for i, target in enumerate(reference, 1):
        for j, token in enumerate(prediction, 1):
            costs[i][j] = min(
                costs[i - 1][j - 1] + (target != token),
                costs[i - 1][j] + 1,
                costs[i][j - 1] + 1,
            )
    i, j = len(reference), len(prediction)
    operations: list[EditOperation] = []
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (reference[i - 1] != prediction[j - 1]):
            operations.append(
                EditOperation(
                    "match" if reference[i - 1] == prediction[j - 1] else "substitution",
                    reference[i - 1],
                    prediction[j - 1],
                )
            )
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            operations.append(EditOperation("deletion", reference[i - 1], ""))
            i -= 1
        elif j and costs[i][j] == costs[i][j - 1] + 1:
            operations.append(EditOperation("insertion", "", prediction[j - 1]))
            j -= 1
        else:
            raise RuntimeError(f"No optimal edit predecessor at reference={i}, prediction={j}")
    result = tuple(reversed(operations))
    if (
        "".join(op.reference_token for op in result) != reference
        or "".join(op.predicted_token for op in result) != prediction
        or sum(op.kind != "match" for op in result) != edit_distance(prediction, reference)
    ):
        raise RuntimeError("Edit path does not reconstruct its inputs and canonical distance")
    return result


def _reference_counts(counts: Counter[EditKind]) -> ReferenceTokenCounts:
    total = counts["match"] + counts["substitution"] + counts["deletion"]
    return ReferenceTokenCounts(
        total,
        counts["match"],
        counts["substitution"],
        counts["deletion"],
        counts["match"] / total if total else None,
    )


def summarize_residuals(
    pairs: tuple[TextPair, ...], source_tokens: frozenset[str]
) -> ResidualSummary:
    """Attribute reference operations by reference token, insertions by prediction."""
    if any(len(token) != 1 for token in source_tokens):
        raise ValueError("Source character inventory must contain single Unicode code points")
    metrics = summarize_text_pairs(pairs)
    seen: Counter[EditKind] = Counter()
    unseen: Counter[EditKind] = Counter()
    insertions: Counter[bool] = Counter()
    for pair in pairs:
        for operation in align_text(pair.reference, pair.prediction):
            if operation.kind == "insertion":
                insertions[operation.predicted_token in source_tokens] += 1
            else:
                group = seen if operation.reference_token in source_tokens else unseen
                group[operation.kind] += 1
    seen_counts, unseen_counts = _reference_counts(seen), _reference_counts(unseen)
    errors = (
        seen_counts.substitutions
        + unseen_counts.substitutions
        + seen_counts.deletions
        + unseen_counts.deletions
        + sum(insertions.values())
    )
    if (
        seen_counts.reference_characters + unseen_counts.reference_characters
        != metrics.reference_characters
        or errors != metrics.edits
    ):
        raise RuntimeError("Residual counts disagree with canonical text metrics")
    return ResidualSummary(
        metrics,
        seen_counts,
        unseen_counts,
        InsertedTokenCounts(insertions[True], insertions[False]),
    )


def audit_residuals(
    references: tuple[PageRecord, ...],
    predictions: tuple[PagePrediction, ...],
    raw_predictions: tuple[PageCharacterPrediction, ...],
    source_tokens: frozenset[str],
) -> RecognitionResidualAudit:
    """Keep deployment line matching separate from reference-conditioned raw crops."""
    if not references or any(not page.annotated or page.characters for page in references):
        raise ValueError("Residual audit requires nonempty line-only target annotations")
    canonical = audit_predictions(references, predictions)
    by_id = {page.page_id: page for page in predictions}
    raw_by_id = {page.page_id: page for page in raw_predictions}
    if len(raw_by_id) != len(raw_predictions) or set(raw_by_id) != set(by_id):
        raise ValueError("Raw predictions must cover the same target pages exactly once")
    deployed: list[TextPair] = []
    conditional: list[TextPair] = []
    for page in references:
        prediction = by_id[page.page_id]
        targets = tuple(line for line in page.lines if line.ignore_reason is None)
        matches = associate_lines(
            tuple(line.polygon for line in prediction.lines),
            tuple(line.polygon for line in targets),
            0.5,
        )
        matched = {j: prediction.lines[i].text for i, j in matches}
        deployed.extend(
            TextPair(page.page_id, line.line_id, line.text, matched.get(j, ""))
            for j, line in enumerate(targets)
        )
        conditional.extend(regroup_raw_characters(page, raw_by_id[page.page_id]))
    deployment = summarize_residuals(tuple(deployed), source_tokens)
    if asdict(deployment.text_metrics) != canonical["all_reference_lines_with_misses"]:
        raise RuntimeError("Deployment reference residuals differ from canonical evaluation")
    complete = object_mapping(canonical["complete_page"], "canonical complete-page metrics")
    extra_edits = (
        int(number(complete["edits"], "complete-page edits")) - deployment.text_metrics.edits
    )
    if extra_edits < 0:
        raise RuntimeError("Reference residuals exceed complete-page edit count")
    return RecognitionResidualAudit(
        deployment, extra_edits, summarize_residuals(tuple(conditional), source_tokens)
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--raw-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Residual evidence already exists: {args.output}")
    source_manifest, target_manifest = (
        args.task / name for name in ("source_train.jsonl", "target_val.jsonl")
    )
    paths = (source_manifest, target_manifest, args.predictions, args.raw_predictions)
    inputs = {str(path.resolve()): file_hash(path) for path in paths}
    code_hash = source_digest()
    source_tokens = frozenset(
        character.token for page in read_pages(source_manifest) for character in page.characters
    )
    if not source_tokens:
        raise ValueError(f"Source training character inventory is empty: {source_manifest}")
    report = audit_residuals(
        read_pages(target_manifest),
        read_predictions(args.predictions),
        read_raw_predictions(args.raw_predictions),
        source_tokens,
    )
    for path, expected in inputs.items():
        if file_hash(Path(path)) != expected:
            raise RuntimeError(f"Residual input changed during evaluation: {path}")
    if source_digest() != code_hash:
        raise RuntimeError("Residual implementation changed during evaluation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "schema": "recognition-residual-audit-v1",
            "passed": True,
            "source_sha256": code_hash,
            "input_sha256": inputs,
            "source_classes": len(source_tokens),
            **asdict(report),
            "scope": (
                "Saved image-only predictions; full source training character inventory; "
                "raw Unicode and all reference lines including empty predictions. "
                "Edit-path ties prefer diagonal, deletion, insertion. Match fractions are "
                "reference-token diagnostics, not spatial crop accuracy; insertions have "
                "separate predicted-token categories. Extra nonignored deployment lines "
                "contribute separate edits to complete-page CER. No target character truth."
            ),
        },
    )


if __name__ == "__main__":
    main()
