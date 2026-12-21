"""Explicit confidence weighting for target segmentation supervision."""

from dataclasses import dataclass
from math import isfinite

from kesar.types import PageRecord, Polygon, PseudoLine, PseudoPage


@dataclass(frozen=True)
class WeightedPolygon:
    polygon: Polygon
    weight: float

    def __post_init__(self) -> None:
        if not isfinite(self.weight) or not 0 < self.weight <= 1:
            raise ValueError("Supervision polygon weight must be finite and in (0, 1]")


def weighted_line_regions(page: PageRecord, pseudo: PseudoPage) -> tuple[WeightedPolygon, ...]:
    """Carry accepted SKE confidence into both regression channels before mining."""
    if all(line.supervision_weight == 1.0 for line in pseudo.lines):
        return ()
    return tuple(
        WeightedPolygon(line.polygon, line.supervision_weight)
        for line in _accepted_ske_lines(page, pseudo)
        if line.supervision_weight != 1.0
    )


def _accepted_ske_lines(page: PageRecord, pseudo: PseudoPage) -> tuple[PseudoLine, ...]:
    if page.page_id != pseudo.page_id or pseudo.stage != "ske":
        raise ValueError("Line supervision requires matching SKE page identities")
    if page.split != "train" or not page.annotated or page.characters:
        raise ValueError("Line supervision requires target line-only training pages")
    references = {line.line_id: line for line in page.lines}
    if (
        len(references) != len(page.lines)
        or {line.line_id for line in pseudo.lines} != set(references)
        or len(pseudo.lines) != len(references)
    ):
        raise ValueError(f"SKE pseudo lines do not cover reference lines exactly: {page.page_id}")
    accepted: list[PseudoLine] = []
    for line in pseudo.lines:
        reference = references[line.line_id]
        if line.polygon != reference.polygon:
            raise ValueError(f"SKE pseudo polygon differs: {page.page_id}, line={line.line_id}")
        if line.status != "accepted":
            continue
        if reference.ignore_reason is not None or not reference.text or not line.boxes:
            raise ValueError(f"Invalid accepted SKE line: {page.page_id}, line={line.line_id}")
        accepted.append(line)
    return tuple(accepted)
