"""Render a predeclared page/line cohort from saved raw character predictions."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from kesar.artifacts.predictions import read_raw_predictions
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import (
    file_hash,
    object_list,
    object_mapping,
    text_value,
    write_json,
)
from kesar.artifacts.weights import read_object
from kesar.data.manifests import read_pages
from kesar.diagnostics.recognition_metrics import regroup_raw_characters
from kesar.geometry import integer_bounds, polygon_bounds
from kesar.types import (
    Box,
    CharacterPrediction,
    LineAnnotation,
    PageCharacterPrediction,
    PageRecord,
)


@dataclass(frozen=True)
class LineView:
    line_id: str
    reference: str
    control: str
    candidate: str
    viewport: tuple[int, int, int, int]
    image: str


@dataclass(frozen=True)
class PageView:
    page_id: str
    image: str
    lines: tuple[LineView, ...]


def panel(
    pixels: Image.Image,
    viewport: tuple[int, int, int, int],
    characters: tuple[CharacterPrediction, ...],
    reference_lines: tuple[LineAnnotation, ...],
    size: tuple[int, int],
    color: str,
) -> Image.Image:
    """Draw original-coordinate boxes after applying one common display transform."""
    x0, y0, x1, y1 = viewport
    output = pixels.crop(viewport).resize(size, Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(output)
    scale_x, scale_y = size[0] / (x1 - x0), size[1] / (y1 - y0)

    def project(x: float, y: float) -> tuple[float, float]:
        return (x - x0) * scale_x, (y - y0) * scale_y

    for character in characters:
        box = character.box
        if box.x1 <= x0 or box.x0 >= x1 or box.y1 <= y0 or box.y0 >= y1:
            continue
        start = project(max(x0, box.x0), max(y0, box.y0))
        end = project(min(x1, box.x1), min(y1, box.y1))
        draw.rectangle((*start, *end), outline=color, width=2)
    for line in reference_lines:
        draw.line(
            [project(x, y) for x, y in (*line.polygon, line.polygon[0])],
            fill="#e13661",
            width=2,
        )
    return output


def triptych(
    pixels: Image.Image,
    viewport: tuple[int, int, int, int],
    control: PageCharacterPrediction,
    candidate: PageCharacterPrediction,
    references: tuple[LineAnnotation, ...],
    size: tuple[int, int],
    title: str,
) -> Image.Image:
    width, height = max(230, size[0]), size[1]
    canvas = Image.new("RGB", (3 * (width + 8), height + 96), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    draw.text((8, 8), title, fill="black", font=font)
    draw.text(
        (8, 32),
        "Red: reference lines only. All intersecting raw crops are shown.",
        fill="black",
        font=font,
    )
    for index, (label, characters, lines, color) in enumerate(
        (
            ("Pixels", (), (), "black"),
            ("Control crops", control.characters, references, "#0087e0"),
            ("Candidate crops", candidate.characters, references, "#00b232"),
        )
    ):
        left = index * (width + 8)
        draw.text((left + 8, 63), label, fill="black", font=font)
        canvas.paste(
            panel(pixels, viewport, characters, lines, size, color),
            (left + (width - size[0]) // 2, 96),
        )
    return canvas


def render_page(
    page: PageRecord,
    selected_line_ids: tuple[str, ...],
    control: PageCharacterPrediction,
    candidate: PageCharacterPrediction,
    output: Path,
) -> PageView:
    if (
        page.characters
        or page.page_id != control.page_id
        or page.page_id != candidate.page_id
        or not selected_line_ids
        or len(set(selected_line_ids)) != len(selected_line_ids)
    ):
        raise ValueError(f"Invalid line-only page or comparison identity: {page.page_id}")
    if file_hash(Path(page.image_path)) != page.image_sha256:
        raise ValueError(f"Prepared image changed: {page.page_id}")
    by_id = {line.line_id: line for line in page.lines}
    references = tuple(by_id[line_id] for line_id in selected_line_ids)
    if any(line.ignore_reason is not None for line in references):
        raise ValueError(f"Selected review lines must be evaluable: {page.page_id}")
    control_text = {p.line_id: p.prediction for p in regroup_raw_characters(page, control)}
    candidate_text = {p.line_id: p.prediction for p in regroup_raw_characters(page, candidate)}
    with Image.open(page.image_path) as original:
        pixels = original.convert("RGB")
    if pixels.size != (page.width, page.height):
        raise ValueError(f"Prepared dimensions changed: {page.page_id}")
    stem = Path(page.page_id).stem
    whole = output / f"{stem}-page.png"
    if whole.exists():
        raise FileExistsError(whole)
    triptych(
        pixels,
        (0, 0, page.width, page.height),
        control,
        candidate,
        references,
        (768, round(768 * page.height / page.width)),
        f"{page.page_id} | whole page | no character ground truth",
    ).save(whole)
    lines: list[LineView] = []
    for line in references:
        bounds = polygon_bounds(line.polygon)
        margin = min(bounds.width, bounds.height) * 0.35
        viewport = integer_bounds(
            Box(
                max(0, bounds.x0 - margin),
                max(0, bounds.y0 - margin),
                min(page.width, bounds.x1 + margin),
                min(page.height, bounds.y1 + margin),
            ),
            page.width,
            page.height,
        )
        width, height = viewport[2] - viewport[0], viewport[3] - viewport[1]
        scale = min(2.0, 460 / width, 950 / height)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        path = output / f"{stem}-line-{line.line_id}.png"
        if path.exists():
            raise FileExistsError(path)
        triptych(
            pixels,
            viewport,
            control,
            candidate,
            (line,),
            size,
            f"{stem}/{line.line_id} | reference {len(line.text)}, control {len(control_text[line.line_id])}, candidate {len(candidate_text[line.line_id])} tokens",
        ).save(path)
        lines.append(
            LineView(
                line.line_id,
                line.text,
                control_text[line.line_id],
                candidate_text[line.line_id],
                viewport,
                str(path),
            )
        )
    return PageView(page.page_id, str(whole), tuple(lines))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output: Path = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    cohort = read_object(args.cohort)
    manifest = Path(text_value(cohort["manifest"], "cohort manifest"))
    if file_hash(manifest) != cohort["manifest_sha256"]:
        raise ValueError("Declared review manifest changed")
    inputs = {
        str(path.resolve()): file_hash(path)
        for path in (
            args.cohort,
            args.control,
            args.candidate,
            manifest,
        )
    }
    source_hash, script_hash = source_digest(), file_hash(Path(__file__))
    pages = {page.page_id: page for page in read_pages(manifest)}
    control_records, candidate_records = (
        read_raw_predictions(args.control),
        read_raw_predictions(args.candidate),
    )
    control = {page.page_id: page for page in control_records}
    candidate = {page.page_id: page for page in candidate_records}
    if (
        set(control) != set(pages)
        or set(candidate) != set(pages)
        or len(control) != len(control_records)
        or len(candidate) != len(candidate_records)
    ):
        raise ValueError("Both arms must cover the complete cohort manifest exactly once")
    selections = tuple(
        object_mapping(row, "cohort page")
        for row in object_list(
            cohort["selected_pages"],
            "cohort pages",
        )
    )
    selected_ids = tuple(text_value(row["page_id"], "cohort page ID") for row in selections)
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("Cohort must contain distinct selected pages")
    output.mkdir(parents=True, exist_ok=False)
    results: list[PageView] = []
    for row, page_id in zip(selections, selected_ids, strict=True):
        page = pages[page_id]
        if page.image_path != row["image_path"] or page.image_sha256 != row["image_sha256"]:
            raise ValueError(f"Cohort image identity changed: {page_id}")
        inputs[page.image_path] = page.image_sha256
        line_ids = tuple(object_mapping(row["selected_lines"], "selected lines"))
        results.append(render_page(page, line_ids, control[page_id], candidate[page_id], output))
    if source_digest() != source_hash or file_hash(Path(__file__)) != script_hash:
        raise RuntimeError("Rendering implementation changed")
    for filename, expected in inputs.items():
        if file_hash(Path(filename)) != expected:
            raise RuntimeError(f"Rendering input changed: {filename}")
    write_json(
        output / "report.json",
        {
            "schema": "matched-abm-cohort-rendering-v1",
            "passed": True,
            "source_sha256": source_hash,
            "script_sha256": script_hash,
            "input_sha256": inputs,
            "images": {str(path): file_hash(path) for path in sorted(output.glob("*.png"))},
            "pages": [asdict(page) for page in results],
            "scope": "Saved raw candidates, no inference or training. Same pixels, viewport and display transform for both arms. All intersecting crops including neighbors remain visible; red outlines are reference lines only. Text is preserved as original Unicode in this report. Rendered images are not evidence of completed human/model visual review; record viewed images and observations separately.",
        },
    )


if __name__ == "__main__":
    main()
