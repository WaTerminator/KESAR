"""Convert the original TKH/MTH and GBACHD annotations into domain records."""

from dataclasses import replace
from pathlib import Path

from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box as image_rectangle

from kesar.artifacts.serialization import number, object_list, object_mapping, text_value
from kesar.data.images import pixel_sha256, read_hashed_rgb
from kesar.geometry import validate_polygon
from kesar.types import Box, CharacterAnnotation, LineAnnotation, PageRecord


def build_page_record(
    image_path: Path,
    dataset: str,
    split: str,
    annotated: bool,
    lines: tuple[LineAnnotation, ...],
    characters: tuple[CharacterAnnotation, ...],
    invalid_character_points: tuple[tuple[str, float, float], ...] = (),
    *,
    page_id: str | None = None,
) -> PageRecord:
    pixels, image_digest = read_hashed_rgb(image_path)
    height, width = pixels.shape[:2]
    normalized_lines: list[LineAnnotation] = []
    issues: list[str] = []
    for line in lines:
        shape = ShapelyPolygon(line.polygon)
        reason = line.ignore_reason
        if not shape.is_valid or shape.area <= 0:
            issues.append(
                f"line {line.line_id}: invalid polygon; conservative ignore envelope; raw={line.polygon!r}"
            )
            shape = shape.convex_hull
            reason = "invalid_polygon"
        clipped = shape.intersection(image_rectangle(0, 0, width, height))
        if not isinstance(clipped, ShapelyPolygon) or clipped.area <= 0:
            raise ValueError(
                f"{image_path.name}/{line.line_id}: no valid polygon remains inside image"
            )
        if not clipped.equals(shape):
            issues.append(f"line {line.line_id}: clipped to image extent; raw={line.polygon!r}")
        polygon = tuple((float(x), float(y)) for x, y in clipped.exterior.coords[:-1])
        try:
            validate_polygon(polygon, width, height)
        except ValueError as error:
            raise ValueError(f"{image_path.name}/{line.line_id}: {error}") from error
        normalized_lines.append(replace(line, polygon=polygon, ignore_reason=reason))
    for identifier, x, y in invalid_character_points:
        affected = [
            index
            for index, line in enumerate(normalized_lines)
            if ShapelyPolygon(line.polygon).covers(Point(x, y))
        ]
        if not affected:
            raise ValueError(
                f"{image_path.name}: degenerate character {identifier} cannot be assigned an ignore region"
            )
        for index in affected:
            normalized_lines[index] = replace(
                normalized_lines[index], ignore_reason="invalid_character_geometry"
            )
        issues.append(
            f"character {identifier}: degenerate box at {(x, y)}; affected lines masked={affected}"
        )
    normalized_characters: list[CharacterAnnotation] = []
    for character in characters:
        box = character.box
        if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height:
            clipped_box = Box(
                max(0.0, box.x0),
                max(0.0, box.y0),
                min(float(width), box.x1),
                min(float(height), box.y1),
            )
            issues.append(f"character {character.token!r}: clipped to image extent; raw={box!r}")
            character = replace(character, box=clipped_box)
        if len(character.token) != 1:
            raise ValueError(f"{image_path.name}: character annotation must contain one codepoint")
        normalized_characters.append(character)
    return PageRecord(
        page_id if page_id is not None else f"{dataset}/{image_path.name}",
        dataset,
        str(image_path.resolve()),
        image_digest,
        pixel_sha256(pixels),
        width,
        height,
        split,
        annotated,
        tuple(normalized_lines),
        tuple(normalized_characters),
        tuple(issues),
    )


def read_primary_page(image_path: Path, dataset: str, split: str) -> PageRecord:
    directory = image_path.parent.parent
    label_path = directory / "label_textline" / f"{image_path.stem}.txt"
    lines: list[LineAnnotation] = []
    for index, raw in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines()):
        parts = raw.rsplit(",", 8)
        if len(parts) != 9:
            raise ValueError(f"{label_path}:{index + 1}: expected text and eight coordinates")
        points = tuple(float(value) for value in parts[1:])
        lines.append(
            LineAnnotation(
                str(index),
                tuple(zip(points[::2], points[1::2])),
                parts[0],
                None if parts[0] else "empty_transcription",
            )
        )
    characters: list[CharacterAnnotation] = []
    invalid_points: list[tuple[str, float, float]] = []
    if dataset == "TKH":
        char_path = directory / "label_char" / f"{image_path.stem}.txt"
        for index, raw in enumerate(char_path.read_text(encoding="utf-8-sig").splitlines()):
            fields = raw.rsplit(maxsplit=4)
            if len(fields) != 5:
                raise ValueError(f"{char_path}:{index + 1}: expected token and four coordinates")
            x0, y0, x1, y1 = (float(value) for value in fields[1:])
            if x1 <= x0 or y1 <= y0:
                invalid_points.append((str(index), (x0 + x1) / 2, (y0 + y1) / 2))
                continue
            characters.append(CharacterAnnotation(Box(x0, y0, x1, y1), fields[0]))
    elif dataset != "MTH":
        raise ValueError(f"Unsupported primary dataset: {dataset}")
    return build_page_record(
        image_path, dataset, split, True, tuple(lines), tuple(characters), tuple(invalid_points)
    )


def read_gbachd_page(image_path: Path, annotations: object, split: str) -> PageRecord:
    lines: list[LineAnnotation] = []
    if annotations is not None:
        for index, value in enumerate(object_list(annotations, image_path.name)):
            item = object_mapping(value, f"{image_path.name}/{index}")
            if set(item) != {"points", "transcription"}:
                raise ValueError(f"Unexpected GBACHD annotation fields: {set(item)}")
            flat = object_list(item["points"], "points")
            if len(flat) < 6 or len(flat) % 2:
                raise ValueError("GBACHD polygon requires coordinate pairs")
            points = tuple(number(value, "polygon coordinate") for value in flat)
            polygon = tuple(zip(points[::2], points[1::2]))
            text = text_value(item["transcription"], "transcription")
            lines.append(
                LineAnnotation(str(index), polygon, text, None if text else "empty_transcription")
            )
    return build_page_record(
        image_path, "GBACHD", split, annotations is not None, tuple(lines), (), ()
    )
