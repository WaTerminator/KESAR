"""Replay the frozen parent and every alternating stage endpoint on validation pages."""

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from kesar.artifacts.checkpoints import (
    LAST_EPOCH,
    inference_weights,
    read_checkpoint,
    read_checkpoint_identity,
)
from kesar.artifacts.joint import JOINT_STAGES, prediction_path, recorded_rounds
from kesar.artifacts.predictions import read_predictions, write_raw_predictions
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import (
    file_hash,
    number,
    object_mapping,
    positive_integer,
    text_value,
    write_json,
)
from kesar.artifacts.weights import JOINT_SCHEMA, load_stage, read_object
from kesar.data.images import read_hashed_rgb
from kesar.data.manifests import read_pages, require_target_lines
from kesar.data.tasks import checked_data_files
from kesar.diagnostics.recognition_metrics import regroup_raw_characters, summarize_text_pairs
from kesar.diagnostics.recognition_residuals import summarize_residuals
from kesar.evaluation import evaluate_pages
from kesar.inference.bundles import ModelBundle, load_inference_bundle
from kesar.inference.characters import predict_raw_characters
from kesar.inference.page import predict_from_scores
from kesar.inference.segmentation import segment_image
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    DistributedContext,
    gather_objects,
    model_digest,
    shard_indices,
    synchronize,
)
from kesar.types import PageCharacterPrediction, PagePrediction, PageRecord


def _restore_parent(
    run: Path,
    parent: dict[str, object],
    bundle: ModelBundle,
    role: str,
    stage: str,
) -> None:
    origin = object_mapping(parent["origin"], "parent origin")
    recorded = object_mapping(origin[role], role)
    path = run / "pretrained" / f"{stage}.pt"
    if recorded["stage"] != stage or file_hash(path) != recorded["checkpoint_sha256"]:
        raise ValueError(f"Frozen joint parent changed: {path}")
    identity = read_checkpoint_identity(parent[role], role)
    weights = inference_weights(
        read_checkpoint(path, identity, positive_integer(recorded["epoch"], stage))
    )
    if weights.parameters != recorded["parameters"]:
        raise ValueError(f"Frozen parent parameter role changed: {path}")
    weights.load_into(bundle.segmenter if role == "segmenter" else bundle.recognizer)


def _replay(
    pages: tuple[PageRecord, ...],
    bundle: ModelBundle,
    context: DistributedContext,
) -> tuple[tuple[PagePrediction, ...], tuple[PageCharacterPrediction, ...]]:
    decode = bundle.origin.recorded_decode
    local: list[tuple[int, PagePrediction, PageCharacterPrediction]] = []
    for index in shard_indices(len(pages), context):
        page = pages[index]
        image, digest = read_hashed_rgb(Path(page.image_path))
        if digest != page.image_sha256:
            raise ValueError(f"Joint validation image changed: {page.image_path}")
        scores = segment_image(image, bundle.segmenter, context.device, decode.short_side)
        args = (
            page.page_id,
            image,
            scores,
            bundle.recognizer,
            bundle.vocabulary,
            context.device,
            decode,
        )
        local.append((index, predict_from_scores(*args), predict_raw_characters(*args)))
    ordered = sorted(
        (item for shard in gather_objects(local, context) for item in shard),
        key=lambda item: item[0],
    )
    if [row[0] for row in ordered] != list(range(len(pages))):
        raise ValueError("Joint replay did not cover each validation page once")
    return tuple(item[1] for item in ordered), tuple(item[2] for item in ordered)


def evaluate_joint(run: Path, output: Path, context: DistributedContext) -> dict[str, object]:
    """Publish all verified pairs together, leaving failed replays retryable."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new joint evaluation directory: {output}")
    if context.primary:
        output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) if context.primary else nullcontext("") as temporary:
        pending = Path(gather_objects(temporary, context)[0]) / "delivery"
        result = _verify_pairs(run, pending, context)
        if context.primary:
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"Joint evaluation output already exists: {output}")
            pending.rename(output)
        synchronize(context)
    return result


def _verify_pairs(run: Path, output: Path, context: DistributedContext) -> dict[str, object]:
    """Only the validation manifest is evaluated. Do not reopen the original parent."""
    identity = object_mapping(read_object(run / "run.json")["identity"], "joint run")
    digest = source_digest()
    if (
        identity.get("schema") != JOINT_SCHEMA
        or identity["source_sha256"] != digest
        or identity["device_type"] != context.device.type
        or identity["world_size"] != context.world_size
    ):
        raise ValueError(
            "Joint replay requires the recorded workflow, source, device and rank count"
        )
    task = Path(text_value(identity["task"], "joint task"))
    if checked_data_files(task, identity) != identity["data_files"]:
        raise ValueError(f"Joint data manifests changed: {task}")
    limits = object_mapping(
        object_mapping(identity["config"], "joint config")["page_limits"], "page limits"
    )
    limit = (
        None
        if limits["validation"] is None
        else positive_integer(limits["validation"], "validation limit")
    )
    pages = read_pages(task / "target_val.jsonl")[:limit]
    require_target_lines(pages, "val")
    # Even a short joint smoke starts from a full-data B2. Keep its seen/unseen split.
    source_tokens = frozenset(
        c.token for p in read_pages(task / "source_train.jsonl") for c in p.characters
    )
    report = read_object(run / "verification.json")
    comparisons = object_mapping(report["comparisons"], "joint comparisons")
    parent = object_mapping(identity["parent"], "joint parent")
    configure_runtime()
    bundle, _ = load_inference_bundle(run, context.device)
    results: dict[str, object] = {}
    cer: dict[str, float] = {}
    if context.primary:
        output.mkdir(parents=True)
    synchronize(context)
    rounds = recorded_rounds(identity)

    def verify(pair: str) -> None:
        recorded = object_mapping(comparisons[pair], pair)
        path = prediction_path(run, pair, rounds[-1])
        if identity.get("checkpoint_policy") == LAST_EPOCH and (
            recorded.get("segmenter_sha256") != model_digest(bundle.segmenter, context)
            or recorded.get("recognizer_sha256") != model_digest(bundle.recognizer, context)
        ):
            raise ValueError(f"Model pair differs from the training endpoint: {pair}")
        if file_hash(path) != recorded["predictions_sha256"]:
            raise ValueError(f"Joint prediction file changed: {path}")
        predictions, raw = _replay(pages, bundle, context)
        metrics = evaluate_pages(pages, predictions, 0.5)
        if (
            predictions != read_predictions(path)
            or metrics != recorded["validation"]
            or (pair == rounds[-1].recognition and metrics != report["validation"])
        ):
            raise ValueError(f"Independent OCR replay differs for {run}/{pair}")
        cer[pair] = number(metrics["cer"], "validation CER")
        pairs = tuple(
            row
            for page, chars in zip(pages, raw, strict=True)
            for row in regroup_raw_characters(page, chars)
        )
        raw_path = output / f"{pair}_raw.jsonl"
        if context.primary:
            write_raw_predictions(raw_path, raw)
        synchronize(context)
        results[pair] = {
            "validation": metrics,
            "conditional": asdict(summarize_residuals(pairs, source_tokens)),
            "nonempty": asdict(summarize_text_pairs(tuple(row for row in pairs if row.prediction))),
            "raw_sha256": file_hash(raw_path),
        }

    # Read only this run's copies, in training order. At each boundary just one
    # model changes, so the first half of round k uses recognizer k - 1.
    _restore_parent(run, parent, bundle, "segmenter", "T3_structure")
    _restore_parent(run, parent, bundle, "recognizer", "T4_recognition")
    verify("t3_t4")
    previous = "t3_t4"
    improvements: dict[str, bool] = {}
    for current in rounds:
        for stage, model, pair in zip(
            JOINT_STAGES,
            (bundle.segmenter, bundle.recognizer),
            (current.segmentation, current.recognition),
            strict=True,
        ):
            load_stage(run, stage, identity, report, joint_round=current).weights.load_into(model)
            verify(pair)
            improvements[pair] = cer[pair] < cer[previous]
            previous = pair
    if set(comparisons) != set(results):
        raise ValueError("Unexpected joint validation pairs")
    if len(rounds) == 1:
        improvements = {"t5_vs_parent": improvements["t5_t4"], "t6_vs_t5": improvements["t5_t6"]}
    improvements["final_vs_parent"] = cer[previous] < cer["t3_t4"]
    if source_digest() != digest:
        raise RuntimeError("Source changed during joint evaluation")
    delivery: dict[str, object] = {
        "passed": True,
        "source_sha256": digest,
        "run_verification_sha256": file_hash(run / "verification.json"),
        "predictions_exact": True,
        "metrics_exact": True,
        "comparisons": results,
        "cer_improved": improvements,
    }
    if context.primary:
        write_json(output / "verification.json", delivery)
    synchronize(context)
    return delivery
