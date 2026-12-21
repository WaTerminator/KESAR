"""Prepare and validate the six partitions of one source-to-target task."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kesar.artifacts.serialization import file_hash, object_mapping, text_value, write_json
from kesar.data.manifests import read_pages, require_target_lines, write_pages
from kesar.data.vocabulary import Vocabulary, build_vocabulary, read_vocabulary
from kesar.types import PageRecord

OFFICIAL_PROTOCOL = "verified-deduplicated-page-hash-v2"
CUSTOM_PROTOCOL = "custom-corpus-page-hash-v1"
PARTITION_SCHEMA = "partition-files-v1"
PARTITIONS = tuple(
    f"{domain}_{split}" for domain in ("source", "target") for split in ("train", "val", "test")
)


@dataclass(frozen=True)
class PreparedTask:
    source_train: tuple[PageRecord, ...]
    source_val: tuple[PageRecord, ...]
    target_train: tuple[PageRecord, ...]
    target_val: tuple[PageRecord, ...]
    vocabulary: Vocabulary


@dataclass(frozen=True)
class _TestHeader:
    page_id: str
    dataset: str
    split: str
    pixel_sha256: str
    annotated: bool


def _test_headers(path: Path) -> tuple[_TestHeader, ...]:
    """Only expose identifiers for split checks. Test annotations never enter PreparedTask."""
    headers: list[_TestHeader] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = object_mapping(json.loads(line), str(path))
            annotated = row.get("annotated")
            if type(annotated) is not bool:
                raise ValueError(f"{path}: annotated must be a boolean")
            headers.append(
                _TestHeader(
                    text_value(row.get("page_id"), "page_id"),
                    text_value(row.get("dataset"), "dataset"),
                    text_value(row.get("split"), "split"),
                    text_value(row.get("pixel_sha256"), "pixel_sha256"),
                    annotated,
                )
            )
    return tuple(headers)


def _check_partitions(
    partitions: Mapping[str, tuple[PageRecord | _TestHeader, ...]],
    official_task: str | None,
) -> None:
    ids: set[str] = set()
    pixels: dict[str, str] = {}
    for name in PARTITIONS:
        domain, split = name.split("_")
        for page in partitions[name]:
            if page.split != split or not page.dataset:
                raise ValueError(f"{name}: wrong page split or missing dataset for {page.page_id}")
            if official_task is not None:
                dataset = "TKH" if domain == "source" else official_task.upper()
                if page.dataset != dataset:
                    raise ValueError(
                        f"{name}: expected {dataset}, got {page.dataset} for {page.page_id}"
                    )
            if not page.page_id or page.page_id in ids:
                raise ValueError(f"{name}: duplicate or empty page_id {page.page_id!r}")
            ids.add(page.page_id)
            if not re.fullmatch("[a-f0-9]{64}", page.pixel_sha256):
                raise ValueError(f"{name}: invalid pixel SHA256 for {page.page_id}")
            previous = pixels.get(page.pixel_sha256)
            if previous is not None:
                raise ValueError(
                    f"Duplicate image pixels across/within splits ({previous} vs {name}): {page.page_id}"
                )
            pixels[page.pixel_sha256] = name


def _check_supervision(partitions: Mapping[str, tuple[PageRecord, ...]]) -> Vocabulary:
    for split in ("train", "val"):
        source = partitions[f"source_{split}"]
        if not source or any(not page.annotated or not page.characters for page in source):
            raise ValueError(f"source_{split} requires character-annotated source pages")
        if any(len(char.token) != 1 for page in source for char in page.characters):
            raise ValueError(f"source_{split} character labels must each be one Unicode codepoint")
        require_target_lines(partitions[f"target_{split}"], split)
    return build_vocabulary(partitions["source_train"] + partitions["target_train"])


def _unknown_occurrences(pages: tuple[PageRecord, ...], vocabulary: Vocabulary) -> int:
    return sum(
        token not in vocabulary.indices
        for page in pages
        for line in page.lines
        for token in line.text
    )


def _partition_hashes(task: Path) -> dict[str, str]:
    paths = [task / f"{name}.jsonl" for name in PARTITIONS] + [task / "vocabulary.json"]
    return {path.name: file_hash(path) for path in paths}


def write_partitions(
    directory: Path, partitions: dict[str, tuple[PageRecord, ...]], official_task: str | None
) -> dict[str, object]:
    """Write the data files and return their summary for the preparation manifest."""
    _check_partitions(partitions, official_task)
    vocabulary = _check_supervision(partitions)
    directory.mkdir(parents=True)
    for name in PARTITIONS:
        write_pages(directory / f"{name}.jsonl", partitions[name])
    write_json(
        directory / "vocabulary.json", {"tokens": vocabulary.tokens, "sha256": vocabulary.digest}
    )
    target_test = partitions["target_test"]
    return {
        "partition_schema": PARTITION_SCHEMA,
        "partition_sha256": _partition_hashes(directory),
        "counts": {name: len(partitions[name]) for name in PARTITIONS},
        "vocabulary_size": len(vocabulary.tokens),
        "vocabulary_sha256": vocabulary.digest,
        "validation_unknown_occurrences": _unknown_occurrences(
            partitions["target_val"], vocabulary
        ),
        "target_test_has_annotations": bool(target_test)
        and all(page.annotated for page in target_test),
    }


def _manifest(task: Path) -> Path:
    task = task.resolve()
    local = task / "manifest.json"
    return local if local.is_file() else task.parent / "manifest.json"


def preparation_digest(task: Path) -> str | None:
    """A plan can be inspected before data exists. Execution always requires the manifest."""
    manifest = _manifest(task)
    return file_hash(manifest) if manifest.is_file() else None


def data_files(task: Path) -> dict[str, str]:
    """Preserve the historical set of hashes used in checkpoint and parent identities."""
    return {path.name: file_hash(path) for path in sorted(task.glob("*.json*"))}


def training_data_identity(task: Path) -> dict[str, object]:
    return {"data_files": data_files(task), "preparation_sha256": preparation_digest(task)}


def checked_data_files(task: Path, identity: dict[str, object]) -> dict[str, str]:
    if "preparation_sha256" in identity and (
        identity["preparation_sha256"] is None
        or identity["preparation_sha256"] != preparation_digest(task)
    ):
        raise ValueError(f"Preparation manifest changed: {task}")
    return data_files(task)


def read_training_data(task: Path) -> PreparedTask:
    task = task.resolve()
    path = _manifest(task)
    manifest = object_mapping(json.loads(path.read_text(encoding="utf-8")), str(path))
    official = path.parent != task
    if official:
        if manifest.get("protocol") != OFFICIAL_PROTOCOL or task.name not in ("mth", "gbachd"):
            raise ValueError(f"Unknown official task or protocol: {task}")
        tasks = object_mapping(manifest.get("tasks"), "official tasks")
        summary = object_mapping(tasks.get(task.name), task.name)
    else:
        if manifest.get("protocol") != CUSTOM_PROTOCOL or manifest.get("task") != task.name:
            raise ValueError(f"Custom manifest task or protocol mismatch: {task}")
        summary = manifest
    # Older published manifests predate per-file hashes. They still undergo all semantic checks.
    if "partition_schema" in summary or "partition_sha256" in summary:
        if summary.get("partition_schema") != PARTITION_SCHEMA or summary.get(
            "partition_sha256"
        ) != _partition_hashes(task):
            raise ValueError(f"Prepared partition files or schema changed: {task}")
    training = {
        name: read_pages(task / f"{name}.jsonl")
        for name in PARTITIONS
        if not name.endswith("_test")
    }
    partitions: dict[str, tuple[PageRecord | _TestHeader, ...]] = dict(training)
    for name in ("source_test", "target_test"):
        partitions[name] = _test_headers(task / f"{name}.jsonl")
    _check_partitions(partitions, task.name if official else None)
    if summary.get("counts") != {name: len(pages) for name, pages in partitions.items()}:
        raise ValueError(f"Prepared partition counts changed: {task}")
    target_test = partitions["target_test"]
    if summary.get("target_test_has_annotations") is not (
        bool(target_test) and all(page.annotated for page in target_test)
    ):
        raise ValueError(f"Target test annotation availability changed: {task}")
    vocabulary = _check_supervision(training)
    if (
        read_vocabulary(task / "vocabulary.json") != vocabulary
        or summary.get("vocabulary_size") != len(vocabulary.tokens)
        or summary.get("vocabulary_sha256") != vocabulary.digest
    ):
        raise ValueError(f"Expected the vocabulary from source_train + target_train only: {task}")
    if summary.get("validation_unknown_occurrences") != _unknown_occurrences(
        training["target_val"], vocabulary
    ):
        raise ValueError(f"Validation out-of-vocabulary counts changed: {task}")
    return PreparedTask(
        training["source_train"],
        training["source_val"],
        training["target_train"],
        training["target_val"],
        vocabulary,
    )
