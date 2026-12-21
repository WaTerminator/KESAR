"""Validated decoder parameters and dataset-specific inference profiles."""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path
from typing import cast

from kesar.artifacts.serialization import object_mapping, text_value


class CharacterDecoder(StrEnum):
    COMPONENTS = "connected_components_v1"
    SEEDED = "core_seeded_watershed_v1"


@dataclass(frozen=True)
class DecodeConfig:
    region_low: float
    region_high: float
    affinity: float
    minimum_component_area: int
    short_side: int
    character_size: int
    recognition_batch: int
    character_threshold: float
    structure_foreground: float
    structure_background: float
    segmentation_teacher_short_side: int
    # Preserve construction and identity of existing v1 profiles and run artifacts.
    character_decoder: CharacterDecoder = CharacterDecoder.COMPONENTS


INITIAL_DECODE = DecodeConfig(0.5, 0.55, 0.36, 9, 768, 96, 256, 0.45, 0.6, 0.05, 960)


def decode_record(config: DecodeConfig) -> dict[str, float | int | str]:
    """Serialize decoder semantics while preserving historical component identities.

    Existing records predate the policy field. Omitting it for the original
    decoder keeps their exact identity; every alternative carries an explicit
    versioned policy. Use this at artifact boundaries instead of `asdict`.
    """
    record = asdict(config)
    record.pop("character_decoder")
    if config.character_decoder != CharacterDecoder.COMPONENTS:
        record["character_decoder"] = config.character_decoder.value
    return cast(dict[str, float | int | str], record)


def decode_from_record(values: Mapping[str, object], context: str) -> DecodeConfig:
    """Parse a serialized decoder dictionary with strict numeric and range checks."""
    defaults = decode_record(INITIAL_DECODE)
    expected = set(defaults)
    optional = {"character_decoder"}
    if not expected <= set(values) or set(values) - expected - optional:
        raise ValueError(f"Inference decode record requires every DecodeConfig field: {context}")
    decoder = CharacterDecoder.COMPONENTS
    if "character_decoder" in values:
        decoder_name = text_value(values["character_decoder"], f"{context}:character_decoder")
        try:
            decoder = CharacterDecoder(decoder_name)
        except ValueError as error:
            raise ValueError(f"Unknown character decoder {decoder_name!r}: {context}") from error
    numeric = {name: value for name, value in values.items() if name != "character_decoder"}
    for name, value in numeric.items():
        if type(value) is not type(defaults[name]) or not isfinite(cast(float | int, value)):
            raise ValueError(
                f"Inference profile field {name} has an invalid numeric type/value: {context}"
            )
    config = DecodeConfig(
        **cast(dict[str, float | int], numeric),  # type: ignore[arg-type]
        character_decoder=decoder,
    )
    if (
        min(config.short_side, config.segmentation_teacher_short_side) < 32
        or min(config.minimum_component_area, config.character_size, config.recognition_batch) < 1
    ):
        raise ValueError(f"Inference profile sizes must be positive (short sides >= 32): {context}")
    thresholds = (
        config.region_low,
        config.region_high,
        config.affinity,
        config.character_threshold,
        config.structure_background,
        config.structure_foreground,
    )
    if (
        not all(0 <= value <= 1 for value in thresholds)
        or config.region_low > config.region_high
        or config.structure_background >= config.structure_foreground
        or (
            decoder == CharacterDecoder.SEEDED
            and config.character_threshold >= config.structure_foreground
        )
    ):
        raise ValueError(f"Inference profile thresholds are invalid: {context}")
    return config


@dataclass(frozen=True)
class InferenceProfile:
    task: str
    decode: DecodeConfig


def read_profile(path: Path, task: str | None = None) -> InferenceProfile:
    document = object_mapping(json.loads(path.read_text()), str(path))
    if set(document) != {"schema", "task", "decode"} or document["schema"] not in (
        "segmentation-inference-v1",
        "segmentation-inference-v2",
    ):
        raise ValueError(f"Invalid inference profile schema: {path}")
    profile_task = text_value(document["task"], f"{path}:task")
    if task is not None and profile_task != task:
        raise ValueError(f"Inference profile schema/task differs from {task}: {path}")
    values = object_mapping(document["decode"], f"{path}:decode")
    if document["schema"] == "segmentation-inference-v1" and "character_decoder" in values:
        raise ValueError(
            f"Inference profile requires every DecodeConfig field exactly once: {path}"
        )
    if document["schema"] == "segmentation-inference-v2" and "character_decoder" not in values:
        raise ValueError(
            f"Inference profile requires every DecodeConfig field exactly once: {path}"
        )
    return InferenceProfile(profile_task, decode_from_record(values, str(path)))
