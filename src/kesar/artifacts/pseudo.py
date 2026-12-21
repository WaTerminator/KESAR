"""Decode serialized pseudo-label records with explicit shape checks."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import cast

from kesar.artifacts.serialization import number, object_list, object_mapping, text_value
from kesar.character_geometry import CharacterGeometry, Quadrilateral, TextDirection
from kesar.types import Box, CharacterAnnotation, PseudoLine, PseudoPage, PseudoStage


def _decode_box(value: object) -> Box:
    box = object_mapping(value, "box")
    return Box(*(number(box[key], key) for key in ("x0", "y0", "x1", "y1")))


def _line_record(line: PseudoLine) -> dict[str, object]:
    record: dict[str, object] = asdict(line)
    if line.supervision_weight == 1.0:
        del record["supervision_weight"]
    if line.geometry is None:
        del record["geometry"]
    if line.propagated_indices is None:
        del record["propagated_indices"]
    return record


def pseudo_record(page: PseudoPage) -> dict[str, object]:
    """Serialize optional SKE weights without changing historical unit-weight records."""
    if (
        page.stage != "ske"
        and page.geometry_schema is None
        and any(line.supervision_weight != 1.0 for line in page.lines)
    ):
        raise ValueError("Nonunit pseudo supervision weights require the SKE stage")
    record: dict[str, object] = {
        "page_id": page.page_id,
        "stage": page.stage,
        "lines": [_line_record(line) for line in page.lines],
    }
    if page.geometry_schema is not None:
        record["geometry_schema"] = page.geometry_schema
    return record


def _decode_geometry(value: object) -> CharacterGeometry | None:
    if value is None:
        return None
    geometry = object_mapping(value, "character geometry")
    quadrilaterals: list[Quadrilateral] = []
    for value in object_list(geometry["quadrilaterals"], "quadrilaterals"):
        quad = object_mapping(value, "quadrilateral")
        points = [
            object_list(point, "vertex") for point in object_list(quad["vertices"], "vertices")
        ]
        if len(points) != 4 or any(len(point) != 2 for point in points):
            raise ValueError("Serialized character geometry requires exactly four 2D vertices")
        vertices = tuple((number(p[0], "x"), number(p[1], "y")) for p in points)
        quadrilaterals.append(Quadrilateral((vertices[0], vertices[1], vertices[2], vertices[3])))
    return CharacterGeometry(
        tuple(quadrilaterals), TextDirection(text_value(geometry["direction"], "text direction"))
    )


def read_pseudo(path: Path) -> tuple[PseudoPage, ...]:
    pages: list[PseudoPage] = []
    for raw in path.read_text().splitlines():
        page = object_mapping(json.loads(raw), "pseudo page")
        lines: list[PseudoLine] = []
        for item in object_list(page["lines"], "pseudo lines"):
            line = object_mapping(item, "pseudo line")
            polygon = tuple(
                tuple(number(value, "coordinate") for value in object_list(point, "point"))
                for point in object_list(line["polygon"], "polygon")
            )
            if any(len(point) != 2 for point in polygon):
                raise ValueError("Pseudo polygon points must have two coordinates")
            characters: list[CharacterAnnotation] = []
            for value in object_list(line["characters"], "characters"):
                character = object_mapping(value, "character")
                characters.append(
                    CharacterAnnotation(
                        _decode_box(character["box"]), text_value(character["token"], "token")
                    )
                )
            positions = None
            if "propagated_indices" in line:
                values = object_list(line["propagated_indices"], "propagated indices")
                if any(type(index) is not int for index in values):
                    raise ValueError("Propagation positions must be integers")
                positions = tuple(cast(int, index) for index in values)
            lines.append(
                PseudoLine(
                    text_value(line["line_id"], "line_id"),
                    tuple((point[0], point[1]) for point in polygon),
                    tuple(_decode_box(box) for box in object_list(line["boxes"], "boxes")),
                    tuple(characters),
                    text_value(line["status"], "status"),
                    text_value(line["detail"], "detail"),
                    text_value(line["predicted_text"], "predicted_text"),
                    int(number(line["direct_matches"], "direct matches")),
                    int(number(line["propagated_matches"], "propagated matches")),
                    number(line.get("supervision_weight", 1.0), "supervision weight"),
                    _decode_geometry(line.get("geometry")),
                    positions,
                )
            )
        stage = text_value(page["stage"], "stage")
        if stage not in ("raw", "ske", "direct", "abm", "ske_refresh", "osr"):
            raise ValueError(f"Unknown pseudo stage: {stage}")
        if (
            stage != "ske"
            and page.get("geometry_schema") is None
            and any(line.supervision_weight != 1.0 for line in lines)
        ):
            raise ValueError("Nonunit pseudo supervision weights require the SKE stage")
        schema = page.get("geometry_schema")
        if schema is not None and schema != "rectified_quadrilaterals_v1":
            raise ValueError(f"Unknown pseudo geometry schema: {schema}")
        pages.append(
            PseudoPage(
                text_value(page["page_id"], "page_id"),
                cast(PseudoStage, stage),
                tuple(lines),
                "rectified_quadrilaterals_v1" if schema is not None else None,
            )
        )
    return tuple(pages)
