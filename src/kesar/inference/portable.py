"""Export and verify a self-contained pair of inference weights."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor, nn

from kesar import METHOD_VERSION
from kesar.artifacts.checkpoints import EMA_PARAMETERS, LAST_EPOCH
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import (
    configuration_digest,
    file_hash,
    object_mapping,
    positive_integer,
    text_value,
    write_json,
)
from kesar.artifacts.weights import read_object
from kesar.data.images import PREPROCESSING_VERSION
from kesar.data.vocabulary import read_vocabulary
from kesar.inference.bundles import ModelBundle, ModelOrigin, StageOrigin, load_inference_bundle
from kesar.inference.config import DecodeConfig, decode_from_record, decode_record, read_profile
from kesar.models.initialization import Initialization
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter

BUNDLE_SCHEMA = "kesar-inference-v1"


def model_record(bundle: ModelBundle) -> dict[str, object]:
    """Record the verified pair without including paths to any training artifacts."""
    origin = bundle.origin
    return {
        "task": origin.task,
        "recipe": origin.recipe,
        "run_identity_sha256": origin.run_identity_sha256,
        "checkpoint_indexed": origin.checkpoint_indexed,
        **(
            {"parent_checkpoint_indexed": origin.parent_checkpoint_indexed}
            if origin.parent_checkpoint_indexed is not None
            else {}
        ),
        "segmenter": asdict(origin.segmenter),
        "recognizer": asdict(origin.recognizer),
        "recorded_decode": decode_record(origin.recorded_decode),
        "vocabulary_sha256": bundle.vocabulary.digest,
        "method_version": METHOD_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
    }


def _inference_state(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def export_bundle(run: Path, output: Path, profile: Path | None) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new inference directory: {output}")
    bundle, decode = load_inference_bundle(run, torch.device("cpu"))
    if profile is not None:
        decode = read_profile(profile, bundle.origin.task).decode
    metadata: dict[str, object] = {
        "schema": BUNDLE_SCHEMA,
        "model": model_record(bundle),
        "decode": decode_record(decode),
        "verification_sha256": file_hash(run / "verification.json"),
        "export_source_sha256": source_digest(),
    }
    identity = object_mapping(read_object(run / "run.json")["identity"], "training identity")
    if identity.get("checkpoint_policy") == LAST_EPOCH:
        metadata["checkpoint_policy"] = LAST_EPOCH
        if bundle.origin.segmenter.stage == "T5_osr":
            config = object_mapping(identity["config"], "training config")
            metadata["joint_rounds"] = positive_integer(config["joint_rounds"], "joint_rounds")
            if bundle.origin.recipe == "B3":
                metadata["osr_scope"] = text_value(config["osr_scope"], "OSR scope")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        full = Path(temporary) / "bundle"
        full.mkdir()
        vocabulary = full / "vocabulary.json"
        write_json(
            vocabulary, {"tokens": bundle.vocabulary.tokens, "sha256": bundle.vocabulary.digest}
        )
        weights = full / "weights.pt"
        torch.save(
            {
                "metadata_sha256": configuration_digest(metadata),
                "segmenter": _inference_state(bundle.segmenter),
                "recognizer": _inference_state(bundle.recognizer),
            },
            weights,
        )
        write_json(
            full / "manifest.json",
            {
                "metadata": metadata,
                "weights_sha256": file_hash(weights),
                "vocabulary_file_sha256": file_hash(vocabulary),
            },
        )
        full.rename(output)


def _stage(value: object) -> StageOrigin:
    stage = object_mapping(value, "stage origin")
    role = text_value(stage.get("parameters"), "inference parameters")
    if role not in (EMA_PARAMETERS, "student"):
        raise ValueError(f"Unknown inference parameter role: {role}")
    return StageOrigin(
        text_value(stage.get("stage"), "stage"),
        positive_integer(stage.get("epoch"), "stage epoch"),
        text_value(stage.get("checkpoint_sha256"), "checkpoint digest"),
        role,
    )


def _origin(model: dict[str, object]) -> ModelOrigin:
    segmenter = _stage(model.get("segmenter"))
    recognizer = _stage(model.get("recognizer"))
    recipe = text_value(model.get("recipe"), "recipe")
    pair = segmenter.stage, recognizer.stage
    if not (
        (pair == ("T3_structure", "T4_recognition") and recipe in ("B1", "B2"))
        or (pair == ("T5_osr", "T6_recognition") and recipe in ("B0", "B1", "B2", "B3"))
    ):
        raise ValueError(f"Unsupported inference stages {pair} for recipe {recipe}")
    task = text_value(model.get("task"), "task")
    if not task.strip() or task != Path(task).name or task == "..":
        raise ValueError(f"Invalid portable model task: {task!r}")
    indexed = model.get("checkpoint_indexed")
    if type(indexed) is not bool:
        raise ValueError("Model must indicate whether the training run indexed its checkpoints")
    parent_indexed = model.get("parent_checkpoint_indexed")
    if parent_indexed is not None and (
        type(parent_indexed) is not bool
        or pair != ("T5_osr", "T6_recognition")
        or recipe not in ("B2", "B3")
        or not indexed
    ):
        raise ValueError("Invalid parent checkpoint index status for joint optimization")
    return ModelOrigin(
        task,
        recipe,
        text_value(model.get("run_identity_sha256"), "run identity digest"),
        indexed,
        segmenter,
        recognizer,
        decode_from_record(
            object_mapping(model.get("recorded_decode"), "recorded decode"), "training run"
        ),
        parent_indexed,
    )


def _load_state(model: nn.Module, value: object, context: str) -> None:
    state = object_mapping(value, context)
    expected = model.state_dict()
    if state.keys() != expected.keys():
        raise ValueError(f"Inference parameter names changed: {context}")
    for key, tensor in state.items():
        if (
            not isinstance(tensor, Tensor)
            or tensor.dtype != expected[key].dtype
            or tensor.shape != expected[key].shape
        ):
            raise ValueError(f"Invalid inference tensor: {context}/{key}")
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)


def load_portable_bundle(directory: Path, device: torch.device) -> tuple[ModelBundle, DecodeConfig]:
    manifest = read_object(directory / "manifest.json")
    if manifest.keys() != {"metadata", "weights_sha256", "vocabulary_file_sha256"}:
        raise ValueError(f"Unexpected or missing inference manifest fields: {directory}")
    metadata = object_mapping(manifest.get("metadata"), "inference metadata")
    model = object_mapping(metadata.get("model"), "inference model pair")
    if (
        metadata.get("schema") != BUNDLE_SCHEMA
        or model.get("method_version") != METHOD_VERSION
        or model.get("preprocessing_version") != PREPROCESSING_VERSION
    ):
        raise ValueError(f"Unsupported inference bundle or preprocessing version: {directory}")
    origin = _origin(model)
    decode = decode_from_record(
        object_mapping(metadata.get("decode"), "deployment decode"), str(directory)
    )
    vocabulary_file = directory / "vocabulary.json"
    vocabulary = read_vocabulary(vocabulary_file)
    if (
        file_hash(vocabulary_file) != manifest.get("vocabulary_file_sha256")
        or model.get("vocabulary_sha256") != vocabulary.digest
    ):
        raise ValueError(f"Inference vocabulary changed: {directory}")
    weights = directory / "weights.pt"
    if file_hash(weights) != manifest.get("weights_sha256"):
        raise ValueError(f"Inference weight file changed: {weights}")
    payload = object_mapping(
        torch.load(weights, map_location="cpu", weights_only=True, mmap=True), str(weights)
    )
    if payload.keys() != {"metadata_sha256", "segmenter", "recognizer"} or payload.get(
        "metadata_sha256"
    ) != configuration_digest(metadata):
        raise ValueError(f"Model and inference metadata differ: {directory}")
    segmenter = Segmenter(Initialization.RANDOM)
    recognizer = Recognizer(len(vocabulary.tokens), Initialization.RANDOM)
    _load_state(segmenter, payload.get("segmenter"), "segmenter")
    _load_state(recognizer, payload.get("recognizer"), "recognizer")
    bundle = ModelBundle(segmenter.to(device), recognizer.to(device), vocabulary, origin)
    return bundle, decode
