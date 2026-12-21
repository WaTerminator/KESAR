"""Compare the declared ABM arms using every validation page and paired resampling."""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from kesar.artifacts.predictions import read_predictions, read_raw_predictions
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, object_mapping, text_value, write_json
from kesar.artifacts.weights import inspect_completed_recognition_stage, read_object
from kesar.data.manifests import read_pages
from kesar.diagnostics.recognition_residuals import audit_residuals
from kesar.inference.config import decode_record, read_profile
from kesar.training.config import OSRScope, read_reference_config
from kesar.types import PageCharacterPrediction, PagePrediction, PageRecord

BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20261026


class EmptyDenominator(ValueError):
    """A bootstrap draw has no observations for at least one arm."""


@dataclass(frozen=True)
class PageStatistics:
    page_id: str
    complete_edits: int
    reference_characters: int
    conditional_similarity_sum: float
    reference_lines: int
    seen_matches: int
    seen_references: int
    unseen_matches: int
    unseen_references: int


@dataclass(frozen=True)
class Metric:
    name: str
    numerator: Callable[[PageStatistics], float]
    denominator: Callable[[PageStatistics], int]


METRICS = (
    Metric("complete_cer", lambda p: p.complete_edits, lambda p: p.reference_characters),
    Metric(
        "conditional_one_minus_ned",
        lambda p: p.conditional_similarity_sum,
        lambda p: p.reference_lines,
    ),
    Metric(
        "conditional_seen_match_fraction", lambda p: p.seen_matches, lambda p: p.seen_references
    ),
    Metric(
        "conditional_unseen_match_fraction",
        lambda p: p.unseen_matches,
        lambda p: p.unseen_references,
    ),
)


@dataclass(frozen=True)
class MetricComparison:
    control: float
    candidate: float
    candidate_minus_control: float
    paired_page_percentile_95_interval: tuple[float, float]
    pages_candidate_higher: int
    pages_candidate_lower: int
    pages_equal: int
    eligible_pages: int


def page_statistics(
    pages: tuple[PageRecord, ...],
    predictions: tuple[PagePrediction, ...],
    raw: tuple[PageCharacterPrediction, ...],
    source_tokens: frozenset[str],
) -> tuple[PageStatistics, ...]:
    by_id, raw_by_id = {p.page_id: p for p in predictions}, {p.page_id: p for p in raw}
    ids = {p.page_id for p in pages}
    if (
        not ids
        or len(ids) != len(pages)
        or set(by_id) != ids
        or set(raw_by_id) != ids
        or len(by_id) != len(predictions)
        or len(raw_by_id) != len(raw)
    ):
        raise ValueError("Both prediction sets must cover every reference page exactly once")
    rows: list[PageStatistics] = []
    for page in pages:
        report = audit_residuals(
            (page,), (by_id[page.page_id],), (raw_by_id[page.page_id],), source_tokens
        )
        deployed, conditioned = (
            report.deployment_reference_lines_with_misses,
            report.conditional_all_raw_candidates,
        )
        similarity = conditioned.text_metrics.one_minus_ned
        if similarity is None:
            raise ValueError(f"Page has no evaluable reference lines: {page.page_id}")
        rows.append(
            PageStatistics(
                page.page_id,
                deployed.text_metrics.edits + report.deployment_extra_prediction_edits,
                deployed.text_metrics.reference_characters,
                similarity * conditioned.text_metrics.lines,
                conditioned.text_metrics.lines,
                conditioned.source_seen.matches,
                conditioned.source_seen.reference_characters,
                conditioned.source_unseen.matches,
                conditioned.source_unseen.reference_characters,
            )
        )
    return tuple(rows)


def compare_counts(
    control: NDArray[np.float64],
    candidate: NDArray[np.float64],
    samples: NDArray[np.int64],
) -> MetricComparison:
    """Require the same reference population on each paired page."""
    if (
        control.ndim != 2
        or control.shape[1] != 2
        or candidate.shape != control.shape
        or not np.array_equal(control[:, 1], candidate[:, 1])
    ):
        raise ValueError("Paired reference metrics require identical denominators")
    return compare_rates(control, candidate, samples)


def compare_rates(
    control: NDArray[np.float64],
    candidate: NDArray[np.float64],
    samples: NDArray[np.int64],
) -> MetricComparison:
    """Pool counts separately for each arm, including prediction-dependent denominators."""
    if (
        control.ndim != 2
        or control.shape[1] != 2
        or candidate.shape != control.shape
        or not np.all(np.isfinite(control))
        or not np.all(np.isfinite(candidate))
        or np.any(control < 0)
        or np.any(candidate < 0)
        or samples.ndim != 2
        or samples.shape[1] != len(control)
        or not samples.size
        or np.any(samples < 0)
        or np.any(samples >= len(control))
    ):
        raise ValueError("Paired counts require finite nonnegative values and valid page samples")
    selected_control = control[samples].sum(axis=1)
    selected_candidate = candidate[samples].sum(axis=1)
    if np.any(selected_control[:, 1] <= 0) or np.any(selected_candidate[:, 1] <= 0):
        raise EmptyDenominator("A resampled reference denominator is empty")
    control_score = float(control[:, 0].sum() / control[:, 1].sum())
    candidate_score = float(candidate[:, 0].sum() / candidate[:, 1].sum())
    differences = (
        selected_candidate[:, 0] / selected_candidate[:, 1]
        - selected_control[:, 0] / selected_control[:, 1]
    )
    lower, upper = np.quantile(differences, (0.025, 0.975))
    eligible = (control[:, 1] > 0) & (candidate[:, 1] > 0)
    # Keep the archived ABM analysis tolerance in numerator units for fixed populations.
    if np.array_equal(control[:, 1], candidate[:, 1]):
        page_differences = candidate[eligible, 0] - control[eligible, 0]
    else:
        page_differences = (
            candidate[eligible, 0] / candidate[eligible, 1]
            - control[eligible, 0] / control[eligible, 1]
        )
    # Ignore floating-point accumulation noise, not small substantive differences.
    equal = np.abs(page_differences) <= 1e-12
    return MetricComparison(
        control_score,
        candidate_score,
        candidate_score - control_score,
        (float(lower), float(upper)),
        int(np.count_nonzero((page_differences > 0) & ~equal)),
        int(np.count_nonzero((page_differences < 0) & ~equal)),
        int(np.count_nonzero(equal)),
        int(np.count_nonzero(eligible)),
    )


def paired_samples(count: int) -> NDArray[np.int64]:
    return np.asarray(
        np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, count, size=(BOOTSTRAP_REPLICATES, count)
        ),
        dtype=np.int64,
    )


def compare_pages(
    control: tuple[PageStatistics, ...], candidate: tuple[PageStatistics, ...]
) -> dict[str, MetricComparison]:
    if not control or tuple(p.page_id for p in control) != tuple(p.page_id for p in candidate):
        raise ValueError("Paired comparison requires identical nonempty page order")
    samples = paired_samples(len(control))
    return {
        metric.name: compare_counts(
            np.asarray(
                [(metric.numerator(p), metric.denominator(p)) for p in control], dtype=np.float64
            ),
            np.asarray(
                [(metric.numerator(p), metric.denominator(p)) for p in candidate], dtype=np.float64
            ),
            samples,
        )
        for metric in METRICS
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    study: Path = args.study.resolve()
    plan_path = study / "formal-plan.json"
    plan = read_object(plan_path)
    inputs = {str(plan_path): file_hash(plan_path)}
    configuration_path = Path(text_value(plan["config"], "planned configuration"))
    profile_path = Path(text_value(plan["profile"], "planned profile"))
    for name, path in (("config", configuration_path), ("profile", profile_path)):
        digest = file_hash(path)
        if digest != plan[f"{name}_sha256"]:
            raise ValueError(f"Declared {name} changed: {path}")
        inputs[str(path)] = digest
    configuration = read_reference_config(configuration_path)
    decode = read_profile(profile_path, configuration.task).decode
    source_hash, script_hash = source_digest(), file_hash(Path(__file__))
    records: dict[str, dict[str, object]] = {}
    stages: dict[str, dict[str, object]] = {}
    rows: dict[str, tuple[PageStatistics, ...]] = {}
    for arm in ("control", "candidate"):
        run, audit = study / f"{arm}-train", study / f"{arm}-complete"
        identity = object_mapping(read_object(run / "run.json")["identity"], f"{arm} identity")
        # Archived ABM runs predate the optional T5 search scope.
        recorded_config = object_mapping(identity["config"], f"{arm} configuration")
        report = read_object(audit / "report.json")
        verification, delivery = (
            read_object(run / "verification.json"),
            read_object(run / "delivery/verification.json"),
        )
        if any(item.get("passed") is not True for item in (report, verification, delivery)):
            raise ValueError(f"Incomplete formal or independent evaluation: {arm}")
        if (
            identity["source_sha256"] != plan["source_sha256"]
            or {"osr_scope": OSRScope.ALL_LINES, **recorded_config} != asdict(configuration)
            or identity["decode"] != decode_record(decode)
            or identity["world_size"] != plan["world_size"]
            or identity["recognition_source"] != plan["recognition_source"]
            or identity["segmentation_source"]
            != object_mapping(plan["segmentation_sources"], "SKE sources")[arm]
            or report["source_sha256"] != plan["source_sha256"]
            or report["split"] != "val"
            or any(
                report.get(key) is not True
                for key in ("models_unchanged", "inputs_unchanged", "deployment_replay_exact")
            )
            or delivery["run_verification_sha256"] != file_hash(run / "verification.json")
        ):
            raise ValueError(f"Formal comparison source, scope or delivery differs: {arm}")
        records[arm] = identity
        if arm == "candidate":
            for key in ("config", "decode", "data_files", "task", "recipe", "entrypoint_sha256"):
                if identity[key] != records["control"][key]:
                    raise ValueError(f"Matched arms differ at {key}")
        task = Path(text_value(identity["task"], "task"))
        stage = inspect_completed_recognition_stage(run, task)
        if stage.completed_epochs != plan["epochs_each"]:
            raise ValueError(f"Completed budget differs from the declared comparison: {arm}")
        stages[arm] = asdict(stage)
        paths = (
            run / "run.json",
            run / "verification.json",
            run / "delivery/verification.json",
            audit / "report.json",
            audit / "inputs.json",
            audit / "predictions.jsonl",
            audit / "raw_characters.jsonl",
            task / "source_train.jsonl",
            task / "target_val.jsonl",
        )
        inputs.update({str(path): file_hash(path) for path in paths})
        for key, name in (
            ("predictions_sha256", "predictions.jsonl"),
            ("raw_characters_sha256", "raw_characters.jsonl"),
            ("input_evidence_sha256", "inputs.json"),
        ):
            if report[key] != inputs[str(audit / name)]:
                raise ValueError(f"Independent evaluation evidence changed: {arm}/{name}")
        for filename, expected in object_mapping(
            read_object(audit / "inputs.json")["file_sha256"], "evaluation inputs"
        ).items():
            path = Path(filename)
            digest = file_hash(path)
            if digest != expected:
                raise ValueError(f"Independent evaluation input changed: {arm}/{path}")
            inputs[str(path)] = digest
        source_tokens = frozenset(
            c.token for p in read_pages(task / "source_train.jsonl") for c in p.characters
        )
        if not source_tokens:
            raise ValueError("Full source training inventory is empty")
        pages = read_pages(task / "target_val.jsonl")
        if len(pages) != plan["validation_pages"]:
            raise ValueError(f"Validation population differs from the declared plan: {arm}")
        rows[arm] = page_statistics(
            pages,
            read_predictions(audit / "predictions.jsonl"),
            read_raw_predictions(audit / "raw_characters.jsonl"),
            source_tokens,
        )
        total = sum(p.complete_edits for p in rows[arm])
        complete = object_mapping(
            object_mapping(report["metrics"], "metrics")["complete_page"], "complete page"
        )
        if (
            total != complete["edits"]
            or sum(p.reference_characters for p in rows[arm]) != complete["reference_characters"]
        ):
            raise RuntimeError(f"Per-page counts differ from independent full evaluation: {arm}")
        conditional = object_mapping(report["conditional_all_raw_candidates"], "conditional metric")
        actual = sum(p.conditional_similarity_sum for p in rows[arm]) / sum(
            p.reference_lines for p in rows[arm]
        )
        if (
            not isinstance(conditional["one_minus_ned"], (int, float))
            or abs(actual - conditional["one_minus_ned"]) > 1e-12
        ):
            raise RuntimeError(f"Per-page conditional metric differs: {arm}")
    comparisons = compare_pages(rows["control"], rows["candidate"])
    if source_digest() != source_hash or file_hash(Path(__file__)) != script_hash:
        raise RuntimeError("Comparison implementation changed")
    for input_filename, expected in inputs.items():
        if file_hash(Path(input_filename)) != expected:
            raise RuntimeError(f"Comparison input changed: {input_filename}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "schema": "matched-abm-page-comparison-v1",
            "passed": True,
            "source_sha256": source_hash,
            "script_sha256": script_hash,
            "input_sha256": inputs,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "page_numerator_equality_tolerance": 1e-12,
            "selected_stages": stages,
            "metrics": {name: asdict(value) for name, value in comparisons.items()},
            "pages": {arm: [asdict(row) for row in values] for arm, values in rows.items()},
            "scope": "All validation pages; paired page-bootstrap percentile intervals for fixed selected models. CER favors lower values; other metrics favor higher values. Counts retain missed and empty reference lines and extra nonignored deployment predictions. Text match fractions are not spatial crop accuracy. Intervals describe page resampling, not training-seed uncertainty, independent-book generalization or paper-test equivalence. No target character truth; no automatic quality acceptance.",
        },
    )


if __name__ == "__main__":
    main()
