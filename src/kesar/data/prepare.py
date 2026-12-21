"""Prepare task-specific manifests, vocabularies and data audit summaries."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kesar.artifacts.serialization import file_hash, object_list, object_mapping, text_value
from kesar.data.adapters import read_gbachd_page, read_primary_page
from kesar.data.manifests import partition_training
from kesar.data.tasks import OFFICIAL_PROTOCOL, write_partitions
from kesar.types import PageRecord


def _read_primary(item: tuple[Path, str, str]) -> PageRecord:
    return read_primary_page(*item)


def _read_gbachd(item: tuple[Path, object, str]) -> PageRecord:
    return read_gbachd_page(*item)


def verified_duplicate_exclusions(pages: tuple[PageRecord, ...], path: Path) -> set[str]:
    """Exclude confirmed duplicate training pages, never the preserved test page."""
    document = object_mapping(json.loads(path.read_text()), str(path))
    if document.get("schema") != 1:
        raise ValueError(f"Unsupported duplicate catalogue schema: {path}")
    by_id = {page.page_id: page for page in pages}
    excluded: set[str] = set()
    visited: set[str] = set()
    for entry in object_list(document["pairs"], "verified duplicate pairs"):
        pair = object_mapping(entry, "duplicate pair")
        members: list[PageRecord] = []
        for value in object_list(pair["members"], "duplicate members"):
            member = object_mapping(value, "duplicate member")
            page_id = text_value(member["page_id"], "page_id")
            if page_id not in by_id or by_id[page_id].image_sha256 != member["image_sha256"]:
                raise ValueError(
                    f"Verified duplicate catalogue does not match the provided image: {page_id}"
                )
            if page_id in visited:
                raise ValueError(f"Duplicate catalogue has overlapping groups: {page_id}")
            visited.add(page_id)
            members.append(by_id[page_id])
        if len(members) != 2 or len({page.dataset for page in members}) != 1:
            raise ValueError("Verified catalogue entries must contain two pages from one dataset")
        if any(page.split not in ("train", "test") for page in members):
            raise ValueError("Resolve duplicate groups before making validation partitions")
        train = sorted(
            (page for page in members if page.split == "train"), key=lambda page: page.page_id
        )
        remove = train if any(page.split == "test" for page in members) else train[1:]
        excluded.update(page.page_id for page in remove)
    return excluded


def prepare_data(
    raw_root: Path,
    gbachd_root: Path,
    old_split_root: Path,
    duplicate_pairs: Path,
    output: Path,
    seed: int,
) -> dict[str, object]:
    if output.exists() or output.with_name(output.name + ".preparing").exists():
        raise FileExistsError(f"Refusing to replace a prepared dataset: {output}")
    primary_inputs: list[tuple[Path, str, str]] = []
    for dataset, folders in (("TKH", ("TKH",)), ("MTH", ("MTH1000", "MTH1200"))):
        names = {
            split: set((old_split_root / f"{dataset}_{split}.txt").read_text().splitlines())
            for split in ("train", "test")
        }
        if names["train"] & names["test"]:
            raise ValueError(f"{dataset}: training/test filenames overlap")
        available: set[str] = set()
        for folder in folders:
            for path in sorted((raw_root / folder / "img").iterdir()):
                if path.is_file():
                    membership = [split for split in names if path.name in names[split]]
                    if len(membership) != 1 or path.name in available:
                        raise ValueError(f"{path}: ambiguous or missing split membership")
                    available.add(path.name)
                    primary_inputs.append((path, dataset, membership[0]))
        if available != names["train"] | names["test"]:
            raise ValueError(f"{dataset}: split lists do not cover exactly the available images")
    labels = object_mapping(
        json.loads((gbachd_root / "train/label.json").read_text()), "GBACHD labels"
    )
    images = sorted((gbachd_root / "train/image").glob("*.jpg"))
    if set(labels) != {path.name for path in images}:
        raise ValueError("GBACHD training images and labels do not correspond exactly")
    gbachd_inputs = [(path, labels[path.name], "train") for path in images]
    gbachd_inputs += [(path, None, "test") for path in sorted((gbachd_root / "test").glob("*.jpg"))]
    with ThreadPoolExecutor(max_workers=4) as pool:
        primary = tuple(pool.map(_read_primary, primary_inputs))
        gbachd = tuple(pool.map(_read_gbachd, gbachd_inputs))
    near_duplicates = verified_duplicate_exclusions(primary + gbachd, duplicate_pairs)
    temporary = output.with_name(output.name + ".preparing")
    temporary.mkdir(parents=True)
    task_reports: dict[str, object] = {}
    source = tuple(page for page in primary if page.dataset == "TKH")
    for task, target_pool in (
        ("mth", tuple(page for page in primary if page.dataset == "MTH")),
        ("gbachd", gbachd),
    ):
        target_test = tuple(page for page in target_pool if page.split == "test")
        test_hashes = {page.pixel_sha256 for page in target_test}
        target_rejected = tuple(
            page
            for page in target_pool
            if page.split == "train"
            and (page.pixel_sha256 in test_hashes or page.page_id in near_duplicates)
        )
        target_train_pool = tuple(
            page for page in target_pool if page.split == "train" and page not in target_rejected
        )
        target_train, target_val = partition_training(target_train_pool, 0.1, seed)
        target_hashes = {page.pixel_sha256 for page in target_pool}
        source_test_hashes = {page.pixel_sha256 for page in source if page.split == "test"}
        source_train_pool = tuple(
            page
            for page in source
            if page.split == "train"
            and page.pixel_sha256 not in target_hashes | source_test_hashes
            and page.page_id not in near_duplicates
        )
        source_train, source_val = partition_training(source_train_pool, 0.1, seed)
        source_test = tuple(
            page
            for page in source
            if page.split == "test" and page.pixel_sha256 not in target_hashes
        )
        partitions = {
            "source_train": source_train,
            "source_val": source_val,
            "source_test": source_test,
            "target_train": target_train,
            "target_val": target_val,
            "target_test": target_test,
        }
        task_reports[task] = {
            **write_partitions(temporary / task, partitions, task),
            "excluded_target_train": [page.page_id for page in target_rejected],
            "excluded_source_train": [
                page.page_id
                for page in source
                if page.split == "train" and page not in source_train_pool
            ],
            "excluded_source_test": [
                page.page_id for page in source if page.split == "test" and page not in source_test
            ],
        }
    gb_tokens = Counter(
        token
        for page in gbachd
        if page.split == "train"
        for line in page.lines
        for token in line.text
    )
    report: dict[str, object] = {
        "protocol": OFFICIAL_PROTOCOL,
        "seed": seed,
        "validation_fraction": 0.1,
        "verified_duplicate_catalogue_sha256": file_hash(duplicate_pairs),
        "verified_duplicate_exclusions": sorted(near_duplicates),
        "grouping_limitation": "Page-level holdout; no verified book identifiers or claim of book-level independence.",
        "transcription_policy": "Raw Unicode codepoints, punctuation and symbols preserved; empty text is not background.",
        "geometry_policy": "Intersect polygons with the image extent; invalid training geometry is conservatively masked, not relabeled or treated as background.",
        "annotation_issues": {
            page.page_id: page.annotation_issues
            for page in primary + gbachd
            if page.annotation_issues
        },
        "ignored_line_counts": dict(
            Counter(
                page.dataset
                for page in primary + gbachd
                for line in page.lines
                if line.ignore_reason is not None
            )
        ),
        "gbachd_label_statistics": {
            "lines": sum(len(page.lines) for page in gbachd),
            "characters": sum(gb_tokens.values()),
            "unique": len(gb_tokens),
        },
        "tasks": task_reports,
    }
    (temporary / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    temporary.rename(output)
    return report
