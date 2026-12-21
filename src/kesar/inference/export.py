"""File-based prediction and derived evaluation of verified model pairs."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import torch

from kesar.artifacts.predictions import write_predictions as save_predictions
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, write_json
from kesar.data.images import pixel_sha256, read_hashed_rgb
from kesar.data.manifests import read_pages
from kesar.evaluation import evaluate_pages
from kesar.geometry import RGBImage
from kesar.inference.bundles import ModelBundle
from kesar.inference.config import INITIAL_DECODE, DecodeConfig, decode_record
from kesar.inference.page import predict_page
from kesar.inference.portable import model_record
from kesar.types import PagePrediction, PageRecord

IOU_THRESHOLD = 0.5
SCORER = "kesar-line-iou-cer-v1"


@dataclass(frozen=True)
class InputImage:
    page_id: str
    image_sha256: str
    pixel_sha256: str
    width: int
    height: int


def _image(path: Path, page_id: str) -> tuple[RGBImage, InputImage]:
    image, digest = read_hashed_rgb(path)
    height, width = image.shape[:2]
    return image, InputImage(page_id, digest, pixel_sha256(image), width, height)


def _predict(
    page_id: str, image: RGBImage, bundle: ModelBundle, device: torch.device, decode: DecodeConfig
) -> PagePrediction:
    return predict_page(
        page_id, image, bundle.segmenter, bundle.recognizer, bundle.vocabulary, device, decode
    )


def check_outputs(output: Path, operation: Literal["predict", "evaluate"]) -> tuple[Path, ...]:
    paths: tuple[Path, ...] = (output, output.with_name(output.name + ".manifest.json"))
    if operation == "evaluate":
        paths += (output.with_name(output.name + ".predictions.jsonl"),)
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Choose new inference output files: {path}")
    return paths


@contextmanager
def _output_files(*paths: Path) -> Iterator[tuple[Path, ...]]:
    """Build adjacent outputs privately and publish the main result last."""
    parent = paths[0].parent
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as temporary:
        pending = tuple(Path(temporary) / path.name for path in paths)
        yield pending
        with ExitStack() as rollback:
            for source, output in reversed(tuple(zip(pending, paths, strict=True))):
                # Reserve each new name exclusively, even if another job finished in the meantime.
                output.touch(exist_ok=False)
                rollback.callback(output.unlink, missing_ok=True)
                source.replace(output)
            rollback.pop_all()


def _report(
    bundle: ModelBundle,
    device: torch.device,
    decode: DecodeConfig,
    images: list[InputImage],
    predictions: Path,
) -> dict[str, object]:
    return {
        "schema": "ocr-output-v1",
        "model": model_record(bundle),
        "decode": decode_record(decode),
        "device": str(device),
        "torch": str(torch.__version__),
        "source_sha256": source_digest(),
        "inputs": [asdict(image) for image in images],
        "predictions_sha256": file_hash(predictions),
    }


def write_predictions(
    images: tuple[Path, ...],
    bundle: ModelBundle,
    device: torch.device,
    output: Path,
    decode: DecodeConfig = INITIAL_DECODE,
) -> None:
    if not images or len({path.name for path in images}) != len(images):
        raise ValueError("Provide at least one image with unique prediction input filenames")
    with _output_files(*check_outputs(output, "predict")) as (result, report):
        inputs: list[InputImage] = []
        predictions: list[PagePrediction] = []
        for path in images:
            image, record = _image(path, path.name)
            inputs.append(record)
            predictions.append(_predict(path.name, image, bundle, device, decode))
        save_predictions(result, tuple(predictions))
        write_json(
            report, {**_report(bundle, device, decode, inputs, result), "operation": "predict"}
        )


def _evaluation_split(pages: tuple[PageRecord, ...]) -> str:
    splits = {page.split for page in pages}
    if len(splits) != 1 or not splits <= {"train", "val", "test"}:
        raise ValueError("Evaluation requires one nonempty train, val or test split")
    if any(not page.page_id for page in pages) or len({page.page_id for page in pages}) != len(
        pages
    ):
        raise ValueError("Evaluation page IDs must be nonempty and unique")
    if any(not page.dataset.strip() for page in pages):
        raise ValueError("Evaluation requires a nonempty dataset name for every page")
    if len({page.pixel_sha256 for page in pages}) != len(pages):
        raise ValueError("Evaluation pages must have unique pixel content")
    if any(not page.annotated for page in pages):
        raise ValueError("Quantitative evaluation is unavailable for pages without annotations")
    if not any(line.ignore_reason is None and line.text for page in pages for line in page.lines):
        raise ValueError("Evaluation requires at least one usable reference line")
    return pages[0].split


def evaluate_manifest(
    manifest: Path,
    bundle: ModelBundle,
    device: torch.device,
    output: Path,
    decode: DecodeConfig = INITIAL_DECODE,
) -> dict[str, object]:
    paths = check_outputs(output, "evaluate")
    digest = file_hash(manifest)
    pages = read_pages(manifest)
    split = _evaluation_split(pages)
    with _output_files(*paths) as (result, report, saved):
        inputs: list[InputImage] = []
        predictions: list[PagePrediction] = []
        for page in pages:
            image, record = _image(Path(page.image_path), page.page_id)
            if record != InputImage(
                page.page_id, page.image_sha256, page.pixel_sha256, page.width, page.height
            ):
                raise ValueError(
                    f"Evaluation image or dimensions changed: {page.page_id} ({page.image_path})"
                )
            inputs.append(record)
            predictions.append(_predict(page.page_id, image, bundle, device, decode))
        if file_hash(manifest) != digest:
            raise ValueError(f"Evaluation manifest changed during prediction: {manifest}")
        metrics = evaluate_pages(pages, tuple(predictions), IOU_THRESHOLD)
        save_predictions(saved, tuple(predictions))
        write_json(result, metrics)
        write_json(
            report,
            {
                **_report(bundle, device, decode, inputs, saved),
                "operation": "evaluate",
                "split": split,
                "datasets": sorted({page.dataset for page in pages}),
                "manifest_sha256": digest,
                "scorer": SCORER,
                "iou_threshold": IOU_THRESHOLD,
                "metrics_sha256": file_hash(result),
            },
        )
    return metrics
