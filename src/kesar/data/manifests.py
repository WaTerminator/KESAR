"""Validated page manifests and deterministic training/validation partitions."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

from kesar.artifacts.serialization import (
    number,
    object_list,
    object_mapping,
    positive_integer,
    text_value,
)
from kesar.types import Box, CharacterAnnotation, LineAnnotation, PageRecord, Polygon


def require_target_lines(pages: tuple[PageRecord, ...], split: str) -> None:
    """Allow blank pages while requiring usable line supervision across the split."""
    for page in pages:
        if page.split != split or not page.annotated or page.characters:
            raise ValueError(
                f"target_{split} requires annotated {split} pages without character truth: {page.page_id}"
            )
    if not any(line.text and line.ignore_reason is None for page in pages for line in page.lines):
        raise ValueError(f"target_{split} has no usable line supervision")


def partition_training(
    pages: tuple[PageRecord, ...], validation_fraction: float, seed: int
) -> tuple[tuple[PageRecord, ...], tuple[PageRecord, ...]]:
    """Named page-hash protocol; this makes no book-level independence claim."""
    if not 0 < validation_fraction < 1 or len(pages) < 2:
        raise ValueError("A development split requires at least two pages and a fraction in (0, 1)")
    if any(page.split != "train" for page in pages):
        raise ValueError("Only the supplied training pool can be partitioned")
    if len({page.pixel_sha256 for page in pages}) != len(pages):
        raise ValueError("Remove duplicate pages before creating a development split")
    ordered = sorted(
        pages, key=lambda page: sha256(f"{seed}:{page.pixel_sha256}".encode()).digest()
    )
    count = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction)))
    return tuple(ordered[count:]), tuple(replace(page, split="val") for page in ordered[:count])


def write_pages(path: Path, pages: tuple[PageRecord, ...]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for page in pages:
            stream.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")


def read_polygon(value: object) -> Polygon:
    points: list[tuple[float, float]] = []
    for item in object_list(value, "polygon"):
        pair = object_list(item, "point")
        if len(pair) != 2:
            raise ValueError("A point must have two coordinates")
        x, y = number(pair[0], "x"), number(pair[1], "y")
        if not isfinite(x) or not isfinite(y):
            raise ValueError(f"Polygon coordinates must be finite: {pair}")
        points.append((x, y))
    return tuple(points)


def read_pages(path: Path) -> tuple[PageRecord, ...]:
    pages: list[PageRecord] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        item = object_mapping(json.loads(raw), str(path))
        lines: list[LineAnnotation] = []
        for value in object_list(item["lines"], "lines"):
            line = object_mapping(value, "line")
            reason = (
                None
                if line["ignore_reason"] is None
                else text_value(line["ignore_reason"], "ignore_reason")
            )
            lines.append(
                LineAnnotation(
                    text_value(line["line_id"], "line_id"),
                    read_polygon(line["polygon"]),
                    text_value(line["text"], "text"),
                    reason,
                )
            )
        characters: list[CharacterAnnotation] = []
        for value in object_list(item["characters"], "characters"):
            char = object_mapping(value, "character")
            box = object_mapping(char["box"], "box")
            characters.append(
                CharacterAnnotation(
                    Box(*(number(box[key], key) for key in ("x0", "y0", "x1", "y1"))),
                    text_value(char["token"], "token"),
                )
            )
        if type(item["annotated"]) is not bool:
            raise ValueError("annotated must be a boolean")
        pages.append(
            PageRecord(
                text_value(item["page_id"], "page_id"),
                text_value(item["dataset"], "dataset"),
                text_value(item["image_path"], "image_path"),
                text_value(item["image_sha256"], "image_sha256"),
                text_value(item["pixel_sha256"], "pixel_sha256"),
                positive_integer(item["width"], "width"),
                positive_integer(item["height"], "height"),
                text_value(item["split"], "split"),
                item["annotated"],
                tuple(lines),
                tuple(characters),
                tuple(
                    text_value(value, "annotation issue")
                    for value in object_list(item["annotation_issues"], "annotation_issues")
                ),
            )
        )
    return tuple(pages)
