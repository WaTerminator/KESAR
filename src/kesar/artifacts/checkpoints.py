"""Typed model identities shared by training and inference checkpoints."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

from kesar import METHOD_VERSION
from kesar.artifacts.serialization import number, object_list, object_mapping, text_value
from kesar.artifacts.serialization import positive_integer as positive_integer
from kesar.data.images import PREPROCESSING_VERSION
from kesar.data.vocabulary import Vocabulary
from kesar.runtime.averaging import ParameterAveraging

STAGE_SCHEMA = "stage-checkpoints-v1"
LAST_EPOCH = "last_epoch"
EMA_PARAMETERS = "ema_with_student_buffers"


@dataclass(frozen=True)
class CheckpointIdentity:
    model: str
    vocabulary_sha256: str
    data_sha256: str
    config_sha256: str
    method_version: str
    preprocessing_version: str


def checkpoint_identity(
    model: str, vocabulary: Vocabulary, data_hash: str, config_hash: str
) -> CheckpointIdentity:
    return CheckpointIdentity(
        model, vocabulary.digest, data_hash, config_hash, METHOD_VERSION, PREPROCESSING_VERSION
    )


def read_checkpoint_identity(value: object, context: str) -> CheckpointIdentity:
    fields = object_mapping(value, context)
    names = (
        "model",
        "vocabulary_sha256",
        "data_sha256",
        "config_sha256",
        "method_version",
        "preprocessing_version",
    )
    if fields.keys() != set(names):
        raise ValueError(f"Checkpoint identity fields differ: {context}")
    return CheckpointIdentity(*(text_value(fields[name], f"{context}:{name}") for name in names))


def checkpoint_name(epoch: int) -> str:
    return f"epoch-{positive_integer(epoch, 'checkpoint epoch'):04d}.pt"


def checkpoint_digests(progress: dict[str, object], directory: Path) -> dict[str, str]:
    """Require a complete index for new runs. Only the requested files need hashing."""
    if progress.get("stage_schema") != STAGE_SCHEMA:
        raise ValueError(f"Missing or unsupported checkpoint index: {directory}")
    entries = object_mapping(progress.get("checkpoints"), f"checkpoint index in {directory}")
    history = object_list(progress["history"], "stage history")
    if entries.keys() != {checkpoint_name(i) for i in range(1, len(history) + 1)}:
        raise ValueError(f"Checkpoint index differs from stage history: {directory}")
    for name, digest in entries.items():
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError(f"Invalid checkpoint digest: {directory / name}")
    return cast(dict[str, str], entries)


@dataclass(frozen=True)
class InferenceWeights:
    state: dict[str, Tensor]
    averaged_names: tuple[str, ...] | None

    @property
    def parameters(self) -> str:
        return EMA_PARAMETERS if self.averaged_names is not None else "student"

    def load_into(self, model: nn.Module) -> None:
        if self.averaged_names is not None and self.averaged_names != tuple(
            name for name, _ in model.named_parameters()
        ):
            raise ValueError("EMA names do not match the model's complete parameter list")
        model.load_state_dict(self.state, strict=True)


def inference_weights(payload: dict[str, object]) -> InferenceWeights:
    """Keep the inference tensors and parameter roles, dropping the training state."""
    names = None
    if payload["schema"] == 3:
        average = object_mapping(payload["parameter_average"], "parameter average")
        names = tuple(cast(list[str], average["names"]))
    return InferenceWeights(cast(dict[str, Tensor], payload["model_state"]), names)


def _model_state(value: object, path: Path) -> dict[str, Tensor]:
    state = object_mapping(value, str(path))
    if not state or not all(isinstance(tensor, Tensor) for tensor in state.values()):
        raise ValueError(f"Invalid or empty checkpoint model state: {path}")
    return cast(dict[str, Tensor], state)


def _verify_average(payload: dict[str, object], path: Path) -> None:
    """Check the evaluation state against the stored EMA parameters and student buffers."""
    if (
        payload.get("inference_parameters") != EMA_PARAMETERS
        or payload.get("teacher_parameters") != "student"
    ):
        raise ValueError(f"EMA checkpoint parameter roles differ: {path}")
    state = _model_state(payload.get("model_state"), path)
    student = _model_state(payload.get("student_state"), path)
    average = object_mapping(payload.get("parameter_average"), f"EMA state in {path}")
    if (
        average.keys() != {"schema", "decay", "updates", "names", "shadow"}
        or not 0 <= number(average.get("decay"), "EMA decay") <= 1
    ):
        raise ValueError(f"Invalid EMA state fields or decay: {path}")
    names = [text_value(k, "EMA name") for k in object_list(average.get("names"), "EMA names")]
    tensors = object_list(average.get("shadow"), "EMA tensors")
    if (
        average.get("schema") != 1
        or positive_integer(average.get("updates"), "EMA updates") != payload["steps"]
        or not names
        or len(names) != len(tensors)
        or len(set(names)) != len(names)
        or not set(names) <= state.keys()
        or state.keys() != student.keys()
    ):
        raise ValueError(f"EMA checkpoint names or update count differ: {path}")
    averaged = dict(zip(names, tensors, strict=True))
    for key, tensor in state.items():
        expected = averaged.get(key, student[key])
        if (
            not isinstance(expected, Tensor)
            or (tensor.shape, tensor.dtype) != (student[key].shape, student[key].dtype)
            or tensor.dtype != expected.dtype
            or not torch.equal(tensor, expected)
        ):
            raise ValueError(
                f"EMA checkpoint has incorrect inference parameters or buffers: {path}, {key}"
            )


def read_checkpoint(
    path: Path, identity: CheckpointIdentity, epoch: int | None
) -> dict[str, object]:
    """Validate a local KESAR payload without moving the optimizer to the inference device."""
    payload = object_mapping(
        torch.load(path, map_location="cpu", weights_only=True, mmap=True), str(path)
    )
    schema = payload.get("schema")
    if (
        type(schema) is not int
        or schema not in (2, 3)
        or payload.get("identity") != asdict(identity)
    ):
        raise ValueError(f"Checkpoint identity differs: {path}")
    completed = positive_integer(payload.get("completed_epochs"), f"completed epochs in {path}")
    if epoch is not None and completed != epoch:
        raise ValueError(f"Checkpoint epoch differs: expected {epoch}, found {completed} in {path}")
    positive_integer(payload.get("steps"), f"optimizer steps in {path}")
    positive_integer(payload.get("world_size"), f"world size in {path}")
    if payload.get("precision") not in ("fp32", "fp16", "bf16"):
        raise ValueError(f"Invalid checkpoint precision: {path}")
    if schema == 3:
        _verify_average(payload, path)
    else:
        _model_state(payload.get("model_state"), path)
        if {
            "student_state",
            "parameter_average",
            "teacher_parameters",
            "inference_parameters",
        } & payload.keys():
            raise ValueError(f"Unexpected EMA fields in student checkpoint: {path}")
    return payload


def read_stage_weights(
    path: Path,
    identity: CheckpointIdentity,
    epoch: int,
    steps: object,
    world_size: object,
    precision: object,
    configuration: dict[str, object],
) -> InferenceWeights:
    """Match a checkpoint to an independently recorded stage and training position."""
    payload = read_checkpoint(path, identity, epoch)
    averaging = ParameterAveraging(
        text_value(configuration.get("parameter_averaging", "none"), "parameter averaging")
    )
    if (
        payload["schema"] != (3 if averaging == ParameterAveraging.SUBMITTED else 2)
        or payload["steps"] != positive_integer(steps, "recorded steps")
        or payload["world_size"] != positive_integer(world_size, "recorded world size")
        or payload["precision"] != precision
    ):
        raise ValueError(f"Checkpoint disagrees with its parent stage or role: {path}")
    return inference_weights(payload)
