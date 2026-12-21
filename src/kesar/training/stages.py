"""Build epoch inputs, shared crop caches and stage checkpoint identities."""

import shutil
from collections.abc import Callable
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from kesar.artifacts.checkpoints import CheckpointIdentity, checkpoint_identity
from kesar.artifacts.serialization import configuration_digest as configuration_digest
from kesar.data.characters import CacheRecord, CharacterSet, character_set, open_character_cache
from kesar.data.datasets import (
    CharacterCache,
    CharacterDataset,
    SegmentationDataset,
    SegmentationSample,
)
from kesar.data.quadrilateral_records import QuadrilateralSegmentationRecord
from kesar.data.vocabulary import Vocabulary
from kesar.inference.config import INITIAL_DECODE, DecodeConfig, decode_record
from kesar.runtime.distributed import (
    DistributedContext,
    gather_objects,
)
from kesar.training.config import ReferenceConfig, StageConfig
from kesar.training.engine import EpochInput
from kesar.training.recipes import adaptation_settings
from kesar.training.recognition_logit_adjustment import (
    class_logit_adjustment,
    validate_recognition_logit_adjustment,
)
from kesar.training.sampling import adaptation_batches, refresh_batches, supervised_batches
from kesar.types import PageRecord, PseudoPage, PseudoStage


def shared_character_cache(
    pages: tuple[PageRecord, ...],
    pseudo: tuple[PseudoPage, ...],
    vocabulary: Vocabulary,
    path: Path,
    context: DistributedContext,
    *,
    selected_pixels: Callable[[PseudoPage], NDArray[np.uint8]] | None = None,
) -> CharacterSet:
    records: list[CacheRecord] = []
    if context.primary:
        candidate = path if path.exists() else path.with_name(path.name + ".generating")
        if candidate != path and candidate.exists() and not (candidate / "artifact.json").exists():
            # Only this run's derived, uncommitted cache is replayed after a crash.
            shutil.rmtree(candidate)
        # Release temporary memory maps before publishing the directory.
        records.append(
            character_set(
                pages, pseudo, vocabulary, candidate, 96, selected_pixels=selected_pixels
            ).record
        )
        if candidate != path:
            candidate.rename(path)
    # Hash once. Every rank opens the immutable files at their final names.
    (verified,) = gather_objects(records, context)[0]
    return open_character_cache(path, verified)


def segmentation_epoch_input(
    records: tuple[SegmentationSample, ...],
    config: StageConfig,
    patch_size: int,
    seed: int,
    source_count: int,
) -> EpochInput:
    if source_count == len(records):
        batches = supervised_batches(source_count, config.global_batch, seed)
    else:
        batches = adaptation_batches(
            source_count,
            len(records) - source_count,
            config.source_batch,
            config.global_batch - config.source_batch,
            seed,
        )
    return EpochInput(
        SegmentationDataset(records, patch_size),
        batches,
        configuration_digest(
            [
                asdict(record)
                if isinstance(record, QuadrilateralSegmentationRecord)
                else {
                    key: value
                    for key, value in asdict(record).items()
                    if key != "line_weights" or record.line_weights
                }
                for record in records
            ]
        ),
    )


def recognition_epoch_input(
    caches: tuple[CharacterCache, ...], config: StageConfig, seed: int
) -> EpochInput:
    dataset = CharacterDataset(caches)
    batches = supervised_batches(len(dataset), config.global_batch, seed)
    if len(caches) > 1:
        source_draws = sum(index < caches[0].count for batch in batches.indices for index in batch)
        batches = replace(
            batches,
            source_draws=source_draws,
            target_draws=sum(len(batch) for batch in batches.indices) - source_draws,
        )
    return EpochInput(dataset, batches, dataset.digest)


def adaptation_recognition_epoch_input(
    caches: tuple[CharacterCache, CharacterCache],
    config: StageConfig,
    seed: int,
    *,
    logit_adjustment_tau: float = 0.0,
    vocabulary_size: int | None = None,
) -> EpochInput:
    """Build the uniform recognition epoch plan with optional long-tail logit adjustment."""
    ordinary = recognition_epoch_input(caches, config, seed)
    return _with_class_adjustment(ordinary, caches, logit_adjustment_tau, vocabulary_size)


def refresh_epoch_input(
    caches: tuple[CharacterCache, CharacterCache],
    config: StageConfig,
    seed: int,
    transcript_count: int,
    tau: float,
    vocabulary_size: int,
) -> EpochInput:
    """Use a paired sampling budget, but keep class counts tied to actual crops."""
    dataset = CharacterDataset(caches)
    batches = refresh_batches(
        caches[0].count, caches[1].count, transcript_count, config.global_batch, seed
    )
    identity = configuration_digest(
        {
            "dataset": dataset.digest,
            "transcript_count": transcript_count,
            "sampling": "paired-refresh-v1",
        }
    )
    return _with_class_adjustment(
        EpochInput(dataset, batches, identity), caches, tau, vocabulary_size
    )


def _with_class_adjustment(
    ordinary: EpochInput,
    caches: tuple[CharacterCache, CharacterCache],
    logit_adjustment_tau: float,
    vocabulary_size: int | None,
) -> EpochInput:
    tau = validate_recognition_logit_adjustment(logit_adjustment_tau)
    if tau == 0.0:
        return ordinary
    if vocabulary_size is None:
        raise ValueError("Recognition logit adjustment requires an explicit vocabulary size")
    adjustment = class_logit_adjustment(caches, vocabulary_size, tau)
    if adjustment is None:
        raise RuntimeError("Positive recognition logit adjustment produced no tensor")
    adjusted_provenance = sha256(
        ordinary.provenance.encode() + adjustment.detach().cpu().numpy().tobytes()
    ).hexdigest()
    return EpochInput(
        ordinary.dataset, ordinary.batches, adjusted_provenance, logit_adjustment=adjustment
    )


def stage_identity(
    name: str,
    stage: StageConfig,
    config: ReferenceConfig,
    vocabulary: Vocabulary,
    data_hash: str,
    code_hash: str,
    parents: tuple[str, ...],
    mechanism: PseudoStage | Literal["source"],
    decode: DecodeConfig = INITIAL_DECODE,
) -> CheckpointIdentity:
    parameters = {
        "stage": asdict(stage),
        "seed": config.seed,
        "patch_size": config.patch_size,
        "precision": config.precision.value,
        "initialization": config.initialization.value,
        "source_sha256": code_hash,
        "parents": parents,
        "mechanism": mechanism,
        "decode": decode_record(decode),
    }
    if mechanism != "source":
        parameters.update(adaptation_settings(mechanism, config))
    return checkpoint_identity(name, vocabulary, data_hash, configuration_digest(parameters))
