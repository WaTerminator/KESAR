"""Run SKE, ABM and OSR on tiny explicit inputs; no weights or datasets required."""

import json
from dataclasses import asdict

import numpy as np

from kesar.data.quadrilateral_targets import ConfidenceRegion, render_quadrilateral_targets
from kesar.inference.submitted_structure import RectifiedProposal, rectified_line_proposal
from kesar.reasoning.matching import abductive_match
from kesar.reasoning.recombination import CandidateScores, Recombination, solve_recombination
from kesar.types import Polygon


def structure_example() -> tuple[RectifiedProposal, tuple[int, int]]:
    pixels = np.full((128, 80, 3), 255, dtype=np.uint8)
    pixels[28:38, 38:47] = 0
    pixels[77:88, 26:35] = 0
    polygon: Polygon = ((35.0, 10.0), (65.0, 20.0), (35.0, 115.0), (5.0, 105.0))
    region = np.zeros_like(pixels)
    # Empty responses exercise the explicit equal-gap branch with RGB ink filtering.
    proposal = rectified_line_proposal(pixels, region, polygon, "甲乙")
    blank = rectified_line_proposal(np.full_like(pixels, 255), region, polygon, "甲乙")
    if (
        len(proposal.geometry.quadrilaterals) != 2
        or not proposal.equal_gap_used
        or proposal.confidence != 0.5
        or blank.geometry.quadrilaterals
        or blank.confidence != 0.5
    ):
        raise AssertionError(
            "Expected ink-filtered equal-gap supervision, including an empty result"
        )
    if not any(q.vertices[0][1] != q.vertices[1][1] for q in proposal.geometry.quadrilaterals):
        raise AssertionError("Expected inverse-mapped quadrilaterals to preserve line rotation")
    # Target projection consumes the four vertices; boxes are derived crop envelopes.
    targets, weights = render_quadrilateral_targets(
        80, 128, (proposal.geometry,), (ConfidenceRegion(polygon, proposal.confidence),)
    )
    counts = (int(np.count_nonzero(targets[0])), int(np.count_nonzero(targets[1])))
    if min(counts) == 0 or weights[50, 30] != proposal.confidence:
        raise AssertionError("Character, affinity and confidence supervision must all be present")
    return proposal, counts


def main() -> None:
    structure, target_pixels = structure_example()
    matching = abductive_match(tuple("错甲"), tuple("乙甲"), 2)
    # Candidate probabilities use a two-token vocabulary; intervals are half-open.
    candidates = (
        CandidateScores(0, 1, (0.5, 0.5)),
        CandidateScores(1, 2, (0.5, 0.5)),
        CandidateScores(2, 3, (0.1, 0.9)),
        CandidateScores(0, 2, (0.9, 0.1)),
        CandidateScores(1, 3, (0.4, 0.6)),
    )
    recombination = solve_recombination(3, (0, 1), candidates, 2)
    if not isinstance(recombination, Recombination):
        raise AssertionError(f"Expected a complete two-character partition: {recombination}")
    assert matching.score == 2
    assert [(segment.start, segment.stop) for segment in recombination.segments] == [(0, 2), (2, 3)]
    print(
        json.dumps(
            {
                "ske": {
                    "procedure": "submitted_rectified_quads_v2",
                    "geometry": asdict(structure.geometry),
                    "derived_crop_boxes": [asdict(box) for box in structure.boxes],
                    "equal_gap_used": structure.equal_gap_used,
                    "confidence": structure.confidence,
                    "target_nonzero_pixels": dict(zip(("region", "affinity"), target_pixels)),
                },
                "abm": asdict(matching),
                "osr": asdict(recombination),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
