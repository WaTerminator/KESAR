"""Prepare validated KESAR task manifests from user-supplied source and target corpora."""

import json
from dataclasses import replace
from pathlib import Path

from kesar.artifacts.serialization import (
    number,
    object_list,
    object_mapping,
    text_value,
    write_json,
)
from kesar.data.adapters import build_page_record
from kesar.data.manifests import partition_training
from kesar.data.tasks import CUSTOM_PROTOCOL, write_partitions
from kesar.types import Box, CharacterAnnotation, LineAnnotation, PageRecord, Polygon


def _parse_polygon(item: dict[str, object], context: str) -> Polygon:
    if "polygon" in item and "points" in item:
        raise ValueError(f"{context}: specify either polygon or points, not both")
    if "polygon" in item:
        vertices = object_list(item["polygon"], f"{context}:polygon")
        if len(vertices) < 3:
            raise ValueError(f"{context}: polygon requires at least three vertices")
        parsed: list[tuple[float, float]] = []
        for vertex in vertices:
            pair = object_list(vertex, f"{context}:vertex")
            if len(pair) != 2:
                raise ValueError(f"{context}: polygon vertex requires [x, y]")
            parsed.append((number(pair[0], "x"), number(pair[1], "y")))
        return tuple(parsed)
    if "points" in item:
        flat = object_list(item["points"], f"{context}:points")
        if len(flat) < 6 or len(flat) % 2:
            raise ValueError(f"{context}: flat points require at least six even coordinates")
        coords = tuple(number(value, "coordinate") for value in flat)
        return tuple(zip(coords[::2], coords[1::2]))
    raise ValueError(f"{context}: line requires a polygon or points field")


def _parse_lines(raw_lines: object, context: str) -> tuple[LineAnnotation, ...]:
    lines: list[LineAnnotation] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(object_list(raw_lines, f"{context}:lines")):
        item = object_mapping(entry, f"{context}:line[{index}]")
        allowed = {"line_id", "polygon", "points", "text", "transcription", "ignore_reason"}
        if set(item) - allowed:
            raise ValueError(f"{context}:line[{index}]: unexpected fields {set(item) - allowed}")
        if "text" in item and "transcription" in item:
            raise ValueError(f"{context}:line[{index}]: specify text or transcription, not both")
        raw_text = item.get("text", item.get("transcription"))
        if raw_text is None:
            raise ValueError(f"{context}:line[{index}]: missing text or transcription")
        text = text_value(raw_text, f"{context}:line[{index}]:text")
        line_id = text_value(item.get("line_id", str(index)), f"{context}:line_id")
        if not line_id or line_id in seen_ids:
            raise ValueError(f"{context}: duplicate or empty line_id {line_id!r}")
        seen_ids.add(line_id)
        polygon = _parse_polygon(item, f"{context}:line[{index}]")
        raw_ignore = item.get("ignore_reason")
        ignore_reason = (
            None
            if raw_ignore is None
            else text_value(raw_ignore, f"{context}:line[{index}]:ignore_reason")
        )
        if not text and ignore_reason is None:
            ignore_reason = "empty_transcription"
        lines.append(LineAnnotation(line_id, polygon, text, ignore_reason))
    return tuple(lines)


def _parse_characters(
    raw_characters: object, context: str
) -> tuple[tuple[CharacterAnnotation, ...], tuple[tuple[str, float, float], ...]]:
    characters: list[CharacterAnnotation] = []
    invalid_points: list[tuple[str, float, float]] = []
    for index, entry in enumerate(object_list(raw_characters, f"{context}:characters")):
        item = object_mapping(entry, f"{context}:character[{index}]")
        if set(item) != {"box", "token"}:
            raise ValueError(f"{context}:character[{index}] requires exactly box and token")
        coords = object_list(item["box"], f"{context}:character[{index}]:box")
        if len(coords) != 4:
            raise ValueError(f"{context}:character[{index}]:box requires [x0, y0, x1, y1]")
        x0, y0, x1, y1 = (number(value, "box coordinate") for value in coords)
        token = text_value(item["token"], f"{context}:character[{index}]:token")
        if len(token) != 1:
            raise ValueError(f"{context}:character[{index}]: token must be a single character")
        if x1 <= x0 or y1 <= y0:
            invalid_points.append((str(index), (x0 + x1) / 2, (y0 + y1) / 2))
            continue
        characters.append(CharacterAnnotation(Box(x0, y0, x1, y1), token))
    return tuple(characters), tuple(invalid_points)


def _read_input_jsonl(
    manifest_path: Path,
    default_dataset: str,
    default_split: str,
    require_characters: bool,
    forbid_characters: bool,
) -> tuple[PageRecord, ...]:
    base_dir = manifest_path.resolve().parent
    records: list[PageRecord] = []
    seen_ids: set[str] = set()
    raw_lines = [line for line in manifest_path.read_text().splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError(f"Custom input manifest is empty: {manifest_path}")
    for line_no, raw in enumerate(raw_lines, start=1):
        context = f"{manifest_path}:{line_no}"
        entry = object_mapping(json.loads(raw), context)
        allowed = {"image", "page_id", "dataset", "split", "annotated", "lines", "characters"}
        if set(entry) - allowed or "image" not in entry:
            raise ValueError(
                f"{context}: requires image and only {sorted(allowed)}, got {sorted(entry)}"
            )
        image_arg = Path(text_value(entry["image"], f"{context}:image"))
        image_path = image_arg if image_arg.is_absolute() else (base_dir / image_arg)
        if not image_path.is_file():
            raise FileNotFoundError(f"{context}: image file does not exist: {image_path}")
        dataset = text_value(entry.get("dataset", default_dataset), f"{context}:dataset")
        split = text_value(entry.get("split", default_split), f"{context}:split")
        if split not in ("train", "val", "test"):
            raise ValueError(f"{context}: split must be train, val or test, got {split!r}")
        annotated_raw = entry.get("annotated", True)
        if not isinstance(annotated_raw, bool):
            raise ValueError(f"{context}: annotated must be a boolean")
        if not annotated_raw and split != "test":
            raise ValueError(f"{context}: unannotated pages are allowed only in the test split")
        lines = _parse_lines(entry.get("lines", []), context) if annotated_raw else ()
        if not annotated_raw and (entry.get("lines") or entry.get("characters")):
            raise ValueError(f"{context}: unannotated pages cannot carry lines or characters")
        characters, invalid_points = (
            _parse_characters(entry["characters"], context)
            if "characters" in entry and entry["characters"] is not None
            else ((), ())
        )
        if forbid_characters and split in ("train", "val") and (characters or invalid_points):
            raise ValueError(
                f"{context}: target train/val pages must be line-only without character truth"
            )
        if require_characters and split in ("train", "val") and not characters:
            raise ValueError(f"{context}: source train/val pages require character box annotations")
        page_id = (
            text_value(entry["page_id"], f"{context}:page_id")
            if "page_id" in entry
            else f"{dataset}/{image_path.name}"
        )
        if not page_id or page_id in seen_ids:
            raise ValueError(f"{context}: duplicate or empty page_id {page_id!r}")
        seen_ids.add(page_id)
        records.append(
            build_page_record(
                image_path,
                dataset,
                split,
                annotated_raw,
                lines,
                characters,
                invalid_points,
                page_id=page_id,
            )
        )
    return tuple(records)


def _split_domain_pages(
    pages: tuple[PageRecord, ...],
    validation_fraction: float,
    seed: int,
    domain: str,
) -> tuple[tuple[PageRecord, ...], tuple[PageRecord, ...], tuple[PageRecord, ...]]:
    train_pool = tuple(page for page in pages if page.split == "train")
    explicit_val = tuple(page for page in pages if page.split == "val")
    test_pages = tuple(page for page in pages if page.split == "test")
    if not train_pool:
        raise ValueError(f"{domain} manifest contains no training pages")
    if explicit_val:
        return train_pool, explicit_val, test_pages
    if len(train_pool) < 2:
        raise ValueError(
            f"{domain} manifest needs at least two training pages to hold out validation, "
            "or an explicit split='val' entry"
        )
    train_pages, val_pages = partition_training(train_pool, validation_fraction, seed)
    return train_pages, val_pages, test_pages


def prepare_custom_task(
    task: str,
    source_manifest: Path,
    target_manifest: Path,
    output: Path,
    *,
    target_test_manifest: Path | None = None,
    validation_fraction: float = 0.1,
    seed: int = 20241020,
) -> dict[str, object]:
    """Validate and write isolated KESAR manifests for a custom source/target corpus."""
    if not task or not task.strip() or Path(task).name != task:
        raise ValueError("Task name must be a nonempty single directory name")
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must lie strictly in (0, 1)")
    task_directory = output / task
    temporary = output / f"{task}.preparing"
    if task_directory.exists() or temporary.exists():
        raise FileExistsError(f"Refusing to overwrite prepared custom task: {task_directory}")
    source_pages = _read_input_jsonl(
        source_manifest,
        default_dataset="source",
        default_split="train",
        require_characters=True,
        forbid_characters=False,
    )
    target_pages = _read_input_jsonl(
        target_manifest,
        default_dataset=task,
        default_split="train",
        require_characters=False,
        forbid_characters=True,
    )
    extra_target_test = (
        _read_input_jsonl(
            target_test_manifest,
            default_dataset=task,
            default_split="test",
            require_characters=False,
            forbid_characters=False,
        )
        if target_test_manifest is not None
        else ()
    )
    if any(page.split != "test" for page in extra_target_test):
        raise ValueError("Target test manifest entries must use split='test'")
    source_train, source_val, source_test = _split_domain_pages(
        source_pages, validation_fraction, seed, "source"
    )
    target_train, target_val, inline_target_test = _split_domain_pages(
        target_pages, validation_fraction, seed + 1, "target"
    )
    target_test = tuple(
        replace(page, split="test") for page in inline_target_test + extra_target_test
    )
    partitions = {
        "source_train": source_train,
        "source_val": source_val,
        "source_test": source_test,
        "target_train": target_train,
        "target_val": target_val,
        "target_test": target_test,
    }
    report = write_partitions(temporary, partitions, None)
    all_pages = source_pages + target_pages + extra_target_test
    summary: dict[str, object] = {
        "protocol": CUSTOM_PROTOCOL,
        "task": task,
        "seed": seed,
        "validation_fraction": validation_fraction,
        **report,
        "annotation_issues": {
            page.page_id: page.annotation_issues for page in all_pages if page.annotation_issues
        },
    }
    write_json(temporary / "manifest.json", summary)
    temporary.rename(task_directory)
    return summary
