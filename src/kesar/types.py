"""Types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from kesar.character_geometry import CharacterGeometry


class TextDirection(StrEnum):
    VERTICAL = "vertical"
    HORIZONTAL = "horizontal"


class RejectReason(StrEnum):
    NO_FOREGROUND = "no_foreground"
    NO_RELIABLE_SCALE = "no_reliable_scale"
    NO_FEASIBLE_PARTITION = "no_feasible_partition"
    UNKNOWN_TOKEN = "unknown_token"
    UNSUPPORTED_LAYOUT = "unsupported_layout"
    MISSING_TRANSCRIPTION = "missing_transcription"


@dataclass(frozen=True)
class Rejected:
    reason: RejectReason
    detail: str


@dataclass(frozen=True)
class Box:
    """An axis-aligned box in continuous, half-open image coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError(f"Non-finite box: {self}")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"Box must have positive area: {self}")

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)


Polygon = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class LineAnnotation:
    line_id: str
    polygon: Polygon
    text: str
    ignore_reason: str | None


@dataclass(frozen=True)
class CharacterAnnotation:
    box: Box
    token: str


@dataclass(frozen=True)
class PageRecord:
    page_id: str
    dataset: str
    image_path: str
    image_sha256: str
    pixel_sha256: str
    width: int
    height: int
    split: str
    annotated: bool
    lines: tuple[LineAnnotation, ...]
    characters: tuple[CharacterAnnotation, ...]
    annotation_issues: tuple[str, ...]


@dataclass(frozen=True)
class LinePrediction:
    polygon: Polygon
    boxes: tuple[Box, ...]
    text: str
    probabilities: tuple[float, ...]


@dataclass(frozen=True)
class PagePrediction:
    page_id: str
    lines: tuple[LinePrediction, ...]


@dataclass(frozen=True)
class CharacterPrediction:
    box: Box
    token: str
    probability: float

    def __post_init__(self) -> None:
        if len(self.token) != 1:
            raise ValueError("A character prediction must contain one Unicode code point")
        if not isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("Character probability must be finite and in [0, 1]")


@dataclass(frozen=True)
class PageCharacterPrediction:
    """All raw character candidates, before assignment to detected lines."""

    page_id: str
    characters: tuple[CharacterPrediction, ...]


PseudoStage = Literal["raw", "ske", "direct", "abm", "ske_refresh", "osr"]


StructureStage = Literal["raw", "ske"]


@dataclass(frozen=True)
class PseudoLine:
    line_id: str
    polygon: Polygon
    boxes: tuple[Box, ...]
    characters: tuple[CharacterAnnotation, ...]
    status: str
    detail: str
    predicted_text: str
    direct_matches: int
    propagated_matches: int
    supervision_weight: float = 1.0
    geometry: CharacterGeometry | None = None
    # Positions in characters. Historical records only preserved the total.
    propagated_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.propagated_indices is not None and (
            len(self.propagated_indices) != self.propagated_matches
            or self.direct_matches + self.propagated_matches != len(self.characters)
            or tuple(sorted(set(self.propagated_indices))) != self.propagated_indices
            or any(
                type(i) is not int or not 0 <= i < len(self.characters)
                for i in self.propagated_indices
            )
        ):
            raise ValueError(f"Invalid propagation positions: line={self.line_id}")
        if not isfinite(self.supervision_weight) or not 0 < self.supervision_weight <= 1:
            raise ValueError("Pseudo-line supervision weight must be finite and in (0, 1]")
        if self.geometry is not None:
            if len(self.geometry.quadrilaterals) != len(self.boxes):
                raise ValueError(f"Quad and crop counts differ: line={self.line_id}")
            for quad, box in zip(self.geometry.quadrilaterals, self.boxes):
                bounds = quad.bounds
                if not (
                    box.x0 <= bounds.x0 < bounds.x1 <= box.x1
                    and box.y0 <= bounds.y0 < bounds.y1 <= box.y1
                ):
                    raise ValueError(f"Crop envelope excludes character geometry: {self.line_id}")


@dataclass(frozen=True)
class PseudoPage:
    page_id: str
    stage: PseudoStage
    lines: tuple[PseudoLine, ...]
    geometry_schema: Literal["rectified_quadrilaterals_v1"] | None = None

    def __post_init__(self) -> None:
        if self.geometry_schema is None:
            if any(line.geometry is not None for line in self.lines):
                raise ValueError("Quadrilateral pseudo labels require an explicit geometry schema")
        elif self.geometry_schema != "rectified_quadrilaterals_v1" or self.stage not in (
            "ske",
            "ske_refresh",
            "osr",
        ):
            raise ValueError(f"Invalid pseudo geometry schema/stage: {self.geometry_schema}")
        elif any(
            (line.geometry is not None) != (line.status in ("accepted", "empty_after_ink_filter"))
            for line in self.lines
        ):
            raise ValueError("Only supervised rectified lines must retain geometry")

    @property
    def groups(self) -> tuple[tuple[Box, ...], ...]:
        return tuple(line.boxes for line in self.lines if line.status == "accepted")

    @property
    def ignored(self) -> tuple[Polygon, ...]:
        return tuple(line.polygon for line in self.lines if line.status != "accepted")

    @property
    def characters(self) -> tuple[CharacterAnnotation, ...]:
        return tuple(character for line in self.lines for character in line.characters)
