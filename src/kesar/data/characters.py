"""Build provenance-checked character crop caches from accepted supervision."""

import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from kesar.artifacts.serialization import file_hash, object_mapping, write_json
from kesar.data.images import PREPROCESSING_VERSION, read_rgb
from kesar.data.vocabulary import Vocabulary
from kesar.geometry import crop_character
from kesar.types import (
    CharacterAnnotation,
    PageRecord,
    PseudoPage,
)


@dataclass(frozen=True)
class CacheRecord:
    samples: int
    size: int
    provenance_sha256: str
    crops_sha256: str
    labels_sha256: str
    schema: str = "character-cache-v2"


@dataclass(frozen=True)
class CharacterSet:
    crops: NDArray[np.uint8]
    labels: NDArray[np.int64]
    record: CacheRecord

    @property
    def provenance_sha256(self) -> str:
        return self.record.provenance_sha256


def _cache_error(cache: Path) -> ValueError:
    return ValueError(
        f"Character cache is incomplete, outdated or its identity or contents changed: {cache}. "
        "Rebuild the derived cache in a fresh directory."
    )


def _cache_record(cache: Path) -> dict[str, object]:
    manifest = cache / "artifact.json"
    if not all((cache / name).is_file() for name in ("artifact.json", "crops.npy", "labels.npy")):
        raise _cache_error(cache)
    try:
        return object_mapping(json.loads(manifest.read_text()), str(manifest))
    except ValueError as error:
        raise _cache_error(cache) from error


def open_character_cache(cache: Path, verified: CacheRecord) -> CharacterSet:
    """Open shared files against the record checked by the process that owns the cache."""
    if _cache_record(cache) != asdict(verified):
        raise _cache_error(cache)
    crops = np.load(cache / "crops.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(cache / "labels.npy", mmap_mode="r", allow_pickle=False)
    if (
        crops.shape != (verified.samples, 1, verified.size, verified.size)
        or labels.shape != (verified.samples,)
        or crops.dtype != np.uint8
        or labels.dtype != np.int64
    ):
        raise ValueError(f"Character cache shape or dtype mismatch: {cache}")
    return CharacterSet(crops, labels, verified)


@dataclass(frozen=True)
class RecognitionCoverage:
    characters: int
    classes: int
    source_unseen_characters: int
    source_unseen_classes: int
    direct_characters: int
    propagated_characters: int
    propagated_source_unseen_characters: int | None


def recognition_coverage(
    pseudo: tuple[PseudoPage, ...], source_tokens: frozenset[str]
) -> RecognitionCoverage:
    """Count actual positive labels relative to the entire source training pool."""
    labels = Counter(character.token for page in pseudo for character in page.characters)
    unseen = labels.keys() - source_tokens
    propagated_unseen = 0
    positions_known = True
    for line in (line for page in pseudo for line in page.lines if line.propagated_matches):
        if line.propagated_indices is None:
            positions_known = False
            break
        propagated_unseen += sum(
            line.characters[i].token in unseen for i in line.propagated_indices
        )
    return RecognitionCoverage(
        sum(labels.values()),
        len(labels),
        sum(labels[token] for token in unseen),
        len(unseen),
        sum(line.direct_matches for page in pseudo for line in page.lines),
        sum(line.propagated_matches for page in pseudo for line in page.lines),
        propagated_unseen if positions_known else None,
    )


def character_set(
    pages: tuple[PageRecord, ...],
    pseudo: tuple[PseudoPage, ...],
    vocabulary: Vocabulary,
    cache: Path,
    size: int,
    *,
    selected_pixels: Callable[[PseudoPage], NDArray[np.uint8]] | None = None,
) -> CharacterSet:
    by_id = {page.page_id: page for page in pseudo}
    if pseudo and (len(by_id) != len(pseudo) or set(by_id) != {page.page_id for page in pages}):
        raise ValueError("Character pseudo labels must match the page IDs exactly")
    annotated: list[tuple[PageRecord, tuple[CharacterAnnotation, ...]]] = []
    for page in pages:
        if not pseudo and not page.annotated:
            raise ValueError(f"Source character set requires annotated pages: {page.page_id}")
        characters = by_id[page.page_id].characters if pseudo else page.characters
        annotated.append((page, characters))
    count = sum(len(characters) for _, characters in annotated)
    if count == 0:
        raise ValueError("No accepted recognition supervision remains")
    provenance = sha256((vocabulary.digest + PREPROCESSING_VERSION).encode())
    for page, characters in annotated:
        provenance.update(
            json.dumps(
                {"page": asdict(page), "characters": [asdict(char) for char in characters]},
                sort_keys=True,
            ).encode()
        )

    def class_indices() -> Iterator[int]:
        for page, chars in annotated:
            for char in chars:
                index = vocabulary.indices.get(char.token, -1)
                if index < 0 and page.split != "val":
                    raise ValueError(
                        f"Token absent from vocabulary on {page.page_id}: {char.token!r}"
                    )
                yield index

    expected = np.fromiter(class_indices(), dtype=np.int64, count=count)
    creating = not cache.exists()
    if creating:
        _write_crops(annotated, expected, cache, size, by_id, selected_pixels)
    else:
        metadata = _cache_record(cache)
        if (
            metadata.get("schema") != CacheRecord.schema
            or metadata.get("samples") != count
            or metadata.get("size") != size
            or metadata.get("provenance_sha256") != provenance.hexdigest()
        ):
            raise _cache_error(cache)
    record = CacheRecord(
        count,
        size,
        provenance.hexdigest(),
        file_hash(cache / "crops.npy"),
        file_hash(cache / "labels.npy"),
    )
    if creating:
        write_json(cache / "artifact.json", asdict(record))
    samples = open_character_cache(cache, record)
    if not np.array_equal(samples.labels, expected):
        raise ValueError(f"Character cache labels disagree with supervision: {cache}")
    return samples


def _write_crops(
    annotated: list[tuple[PageRecord, tuple[CharacterAnnotation, ...]]],
    labels: NDArray[np.int64],
    cache: Path,
    size: int,
    by_id: dict[str, PseudoPage],
    selected_pixels: Callable[[PseudoPage], NDArray[np.uint8]] | None,
) -> None:
    cache.mkdir(parents=True)
    crops = np.lib.format.open_memmap(
        cache / "crops.npy", mode="w+", dtype=np.uint8, shape=(len(labels), 1, size, size)
    )  # type: ignore[no-untyped-call]
    offset = 0
    for page, characters in annotated:
        if selected_pixels is not None:
            pixels = selected_pixels(by_id[page.page_id])
            if pixels.shape != (len(characters), 1, size, size) or pixels.dtype != np.uint8:
                raise ValueError(f"Invalid selected character crops: {page.page_id}")
            crops[offset : offset + len(characters)] = pixels
            offset += len(characters)
            continue
        if file_hash(Path(page.image_path)) != page.image_sha256:
            raise ValueError(f"Source image changed: {page.image_path}")
        image = read_rgb(page.image_path)
        for character in characters:
            crops[offset] = np.rint(crop_character(image, character.box, size, None) * 255).astype(
                np.uint8
            )
            offset += 1
    crops.flush()
    np.save(cache / "labels.npy", labels)
