"""Load verified segmentation/recognition pairs from completed run artifacts."""

from dataclasses import dataclass
from pathlib import Path

import torch

from kesar.artifacts.checkpoints import (
    STAGE_SCHEMA,
    checkpoint_identity,
    inference_weights,
    positive_integer,
    read_checkpoint,
    read_checkpoint_identity,
)
from kesar.artifacts.recognition_selection import inspect_recognition_selection
from kesar.artifacts.serialization import (
    configuration_digest,
    file_hash,
    object_mapping,
    text_value,
)
from kesar.artifacts.weights import JOINT_SCHEMA, FrozenStage, LoadedStage, load_stage, read_object
from kesar.data.vocabulary import Vocabulary, read_vocabulary
from kesar.inference.config import INITIAL_DECODE, DecodeConfig, decode_from_record
from kesar.models.initialization import Initialization
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter


@dataclass(frozen=True)
class StageOrigin:
    stage: str
    epoch: int
    checkpoint_sha256: str
    parameters: str

    @classmethod
    def from_stage(cls, loaded: LoadedStage) -> "StageOrigin":
        stage = loaded.frozen
        return cls(
            stage.stage, stage.best_epoch, stage.checkpoint_sha256, loaded.weights.parameters
        )


@dataclass(frozen=True)
class ModelOrigin:
    task: str
    recipe: str
    run_identity_sha256: str
    checkpoint_indexed: bool
    segmenter: StageOrigin
    recognizer: StageOrigin
    recorded_decode: DecodeConfig
    parent_checkpoint_indexed: bool | None = None

    @classmethod
    def from_run(
        cls,
        identity: dict[str, object],
        segmenter: StageOrigin,
        recognizer: StageOrigin,
        decode: DecodeConfig,
    ) -> "ModelOrigin":
        parent_indexed = None
        if identity.get("schema") == JOINT_SCHEMA:
            parent = object_mapping(identity.get("parent"), "joint parent")
            origin = object_mapping(parent.get("origin"), "joint parent origin")
            indexed = origin.get("checkpoint_indexed")
            if type(indexed) is not bool:
                raise ValueError("Missing checkpoint index status for the B2 parent")
            parent_indexed = indexed
        return cls(
            Path(text_value(identity["task"], "training task")).name,
            text_value(identity["recipe"], "training recipe"),
            configuration_digest(identity),
            identity.get("stage_schema") == STAGE_SCHEMA,
            segmenter,
            recognizer,
            decode,
            parent_indexed,
        )


@dataclass(frozen=True)
class ModelBundle:
    segmenter: Segmenter
    recognizer: Recognizer
    vocabulary: Vocabulary
    origin: ModelOrigin


def _run_identity(run: Path) -> dict[str, object]:
    return object_mapping(read_object(run / "run.json").get("identity"), f"run identity in {run}")


def load_reference_bundle(
    run_directory: Path, device: torch.device, *, report: dict[str, object] | None = None
) -> ModelBundle:
    identity = _run_identity(run_directory)
    if identity.get("schema") not in ("reference-v1", JOINT_SCHEMA):
        raise ValueError(f"Expected a complete reference run: {run_directory}")
    decode = INITIAL_DECODE
    if identity["schema"] == JOINT_SCHEMA:
        if (
            identity.get("recipe") not in ("B2", "B3")
            or identity.get("stage_schema") != STAGE_SCHEMA
        ):
            raise ValueError(f"Invalid joint optimization identity: {run_directory}")
    if identity["schema"] == JOINT_SCHEMA or "decode" in identity:
        decode = decode_from_record(
            object_mapping(identity["decode"], "recorded decode"), str(run_directory)
        )
    vocabulary = read_vocabulary(run_directory / "vocabulary.json")
    segmenter = Segmenter(Initialization.RANDOM).to(device)
    recognizer = Recognizer(len(vocabulary.tokens), Initialization.RANDOM).to(device)
    origins: list[StageOrigin] = []
    for stage, model in (("T5_osr", segmenter), ("T6_recognition", recognizer)):
        loaded = load_stage(run_directory, stage, identity, report)
        loaded.weights.load_into(model)
        model.eval().requires_grad_(False)
        origins.append(StageOrigin.from_stage(loaded))
    origin = ModelOrigin.from_run(identity, origins[0], origins[1], decode)
    return ModelBundle(segmenter, recognizer, vocabulary, origin)


def load_recognition_bundle(
    run_directory: Path,
    device: torch.device,
    *,
    report: dict[str, object] | None = None,
    selected: FrozenStage | None = None,
) -> ModelBundle:
    """Load local T3 and T4, including the training-time check before the report exists."""
    identity = _run_identity(run_directory)
    if (
        identity.get("schema") not in ("reference-recognition-v1", "reference-recognition-v2")
        or identity.get("recipe") not in ("B1", "B2")
        or (identity.get("recipe") == "B2" and identity["schema"] != "reference-recognition-v2")
    ):
        raise ValueError(f"Expected a B1/B2 recognition continuation: {run_directory}")
    source = object_mapping(identity["segmentation_source"], "segmentation source")
    stage = object_mapping(source["t3"], "frozen T3")
    vocabulary = read_vocabulary(run_directory / "vocabulary.json")
    checkpoint = run_directory / "pretrained/T3_structure.pt"
    recorded = read_checkpoint_identity(stage["identity"], "frozen T3")
    if (
        source["data_files"] != identity["data_files"]
        or source["task"] != identity["task"]
        or stage.get("stage") != "T3_structure"
        or recorded
        != checkpoint_identity(
            "resnet50_unetpp", vocabulary, recorded.data_sha256, recorded.config_sha256
        )
        or file_hash(checkpoint) != stage["checkpoint_sha256"]
    ):
        raise ValueError(f"Frozen T3 weights or task changed: {checkpoint}")
    epoch = positive_integer(stage["best_epoch"], "selected T3 epoch")
    if epoch > positive_integer(stage["completed_epochs"], "completed T3 epochs"):
        raise ValueError(f"Selected T3 epoch is outside completed history: {checkpoint}")
    segmenter = Segmenter(Initialization.RANDOM).to(device)
    weights = inference_weights(read_checkpoint(checkpoint, recorded, epoch))
    weights.load_into(segmenter)
    segmentation = StageOrigin(
        "T3_structure",
        epoch,
        text_value(stage["checkpoint_sha256"], "T3 SHA256"),
        weights.parameters,
    )
    del weights
    loaded = load_stage(
        run_directory.resolve(),
        "T4_recognition",
        identity,
        report,
        epoch=selected.best_epoch if selected else None,
    )
    if selected is not None and loaded.frozen != selected:
        raise ValueError(f"Selected T4 checkpoint changed: {run_directory}")
    recognizer = Recognizer(len(vocabulary.tokens), Initialization.RANDOM).to(device)
    loaded.weights.load_into(recognizer)
    segmenter.eval().requires_grad_(False)
    recognizer.eval().requires_grad_(False)
    decode = decode_from_record(
        object_mapping(identity["decode"], "run decode"), str(run_directory)
    )
    origin = ModelOrigin.from_run(identity, segmentation, StageOrigin.from_stage(loaded), decode)
    return ModelBundle(segmenter, recognizer, vocabulary, origin)


def load_inference_bundle(
    run_directory: Path, device: torch.device
) -> tuple[ModelBundle, DecodeConfig]:
    """Public inference requires a completed run, independently of the training checkout."""
    identity = _run_identity(run_directory)
    report = read_object(run_directory / "verification.json")
    config = object_mapping(identity.get("config"), "run configuration")
    training_source = text_value(identity.get("source_sha256"), "training source digest")
    if (
        report.get("passed") is not True
        or report.get("run_identity") != identity
        or not training_source
        or report.get("source_sha256") != training_source
        or Path(text_value(identity.get("task"), "run task")).name != config.get("task")
    ):
        raise ValueError(f"Run has not passed verification: {run_directory}")
    schema = identity.get("schema")
    if schema in ("reference-recognition-v1", "reference-recognition-v2"):
        bundle = load_recognition_bundle(run_directory, device, report=report)
        return bundle, bundle.origin.recorded_decode
    if schema in ("reference-v1", JOINT_SCHEMA):
        bundle = load_reference_bundle(run_directory, device, report=report)
        return bundle, bundle.origin.recorded_decode
    raise ValueError(f"Unsupported OCR run schema {schema!r}: {run_directory}")


def load_selected_recognition_bundle(
    run_directory: Path, evidence: Path, device: torch.device
) -> ModelBundle:
    """Load a separately selected T4 checkpoint while preserving the original bundle."""
    identity = _run_identity(run_directory)
    task = Path(text_value(identity["task"], "recognition task"))
    selected = inspect_recognition_selection(run_directory, task, evidence)
    return load_recognition_bundle(
        run_directory,
        device,
        report=read_object(run_directory / "verification.json"),
        selected=selected.stage,
    )
