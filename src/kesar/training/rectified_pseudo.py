"""Line-supervised SKE snapshots retaining the original character quadrilaterals."""

from kesar.data.vocabulary import Vocabulary
from kesar.geometry import RGBImage
from kesar.inference.scores import PageScores
from kesar.inference.submitted_structure import rectified_line_proposal, submitted_page_region
from kesar.types import PageRecord, PseudoLine, PseudoPage


def rectified_structure_pseudo(
    page: PageRecord, image: RGBImage, scores: PageScores, vocabulary: Vocabulary
) -> PseudoPage:
    if page.split != "train" or not page.annotated or page.characters:
        raise ValueError(f"Rectified SKE requires line-only training data: {page.page_id}")
    region = submitted_page_region(scores)
    lines: list[PseudoLine] = []
    for line in page.lines:
        if line.ignore_reason is not None:
            lines.append(
                PseudoLine(
                    line.line_id,
                    line.polygon,
                    (),
                    (),
                    "ignored_annotation",
                    line.ignore_reason,
                    "",
                    0,
                    0,
                )
            )
            continue
        vocabulary.encode(line.text)
        try:
            proposal = rectified_line_proposal(image, region, line.polygon, line.text)
        except ValueError as error:
            raise ValueError(
                f"Invalid SKE geometry: page={page.page_id}, line={line.line_id}: {error}"
            ) from error
        lines.append(
            PseudoLine(
                line.line_id,
                line.polygon,
                proposal.boxes,
                (),
                "accepted" if proposal.boxes else "empty_after_ink_filter",
                f"Rectified SKE shape_count={proposal.shape_count}; equal_gap={proposal.equal_gap_used}",
                "",
                0,
                0,
                proposal.confidence,
                proposal.geometry,
            )
        )
    return PseudoPage(page.page_id, "ske", tuple(lines), "rectified_quadrilaterals_v1")
