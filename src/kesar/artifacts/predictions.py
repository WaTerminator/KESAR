"""Read saved page predictions without loading a model runtime."""

import json
from dataclasses import asdict
from pathlib import Path

from kesar.artifacts.serialization import number, object_list, object_mapping, text_value
from kesar.data.manifests import read_polygon
from kesar.types import (
    Box,
    CharacterPrediction,
    LinePrediction,
    PageCharacterPrediction,
    PagePrediction,
)


def _read_box(value: object) -> Box:
    box = object_mapping(value, "predicted box")
    return Box(*(number(box[key], key) for key in ("x0", "y0", "x1", "y1")))


def read_predictions(path: Path) -> tuple[PagePrediction, ...]:
    pages: list[PagePrediction] = []
    for raw in path.read_text().splitlines():
        value = object_mapping(json.loads(raw), str(path))
        lines: list[LinePrediction] = []
        for item in object_list(value["lines"], "prediction lines"):
            line = object_mapping(item, "prediction line")
            boxes: list[Box] = []
            for record in object_list(line["boxes"], "predicted boxes"):
                boxes.append(_read_box(record))
            lines.append(
                LinePrediction(
                    read_polygon(line["polygon"]),
                    tuple(boxes),
                    text_value(line["text"], "prediction text"),
                    tuple(
                        number(p, "probability")
                        for p in object_list(line["probabilities"], "probabilities")
                    ),
                )
            )
        pages.append(PagePrediction(text_value(value["page_id"], "page ID"), tuple(lines)))
    if len({page.page_id for page in pages}) != len(pages):
        raise ValueError(f"Prediction page IDs must be unique: {path}")
    return tuple(pages)


def read_raw_predictions(path: Path) -> tuple[PageCharacterPrediction, ...]:
    pages: list[PageCharacterPrediction] = []
    for raw in path.read_text().splitlines():
        value = object_mapping(json.loads(raw), str(path))
        characters: list[CharacterPrediction] = []
        for item in object_list(value["characters"], "raw characters"):
            character = object_mapping(item, "raw character")
            characters.append(
                CharacterPrediction(
                    _read_box(character["box"]),
                    text_value(character["token"], "predicted token"),
                    number(character["probability"], "predicted probability"),
                )
            )
        pages.append(
            PageCharacterPrediction(text_value(value["page_id"], "page ID"), tuple(characters))
        )
    if len({page.page_id for page in pages}) != len(pages):
        raise ValueError(f"Prediction page IDs must be unique: {path}")
    return tuple(pages)


def write_predictions(path: Path, pages: tuple[PagePrediction, ...]) -> None:
    pending = path.with_suffix(path.suffix + ".writing")
    with pending.open("w") as stream:
        for page in pages:
            stream.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")
    pending.replace(path)


def write_raw_predictions(path: Path, pages: tuple[PageCharacterPrediction, ...]) -> None:
    pending = path.with_suffix(path.suffix + ".writing")
    with pending.open("w") as stream:
        for page in pages:
            stream.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")
    pending.replace(path)
