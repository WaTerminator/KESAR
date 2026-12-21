"""Lossless Unicode character vocabularies with explicit unknown-token handling."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from kesar.artifacts.serialization import object_list, object_mapping, text_value
from kesar.types import PageRecord


@dataclass(frozen=True)
class Vocabulary:
    tokens: tuple[str, ...]
    indices: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.tokens or any(len(token) != 1 for token in self.tokens):
            raise ValueError("Vocabulary must contain nonempty Unicode codepoints")
        if self.tokens != tuple(sorted(set(self.tokens))):
            raise ValueError("Vocabulary must be unique and sorted by Unicode codepoint")
        object.__setattr__(
            self,
            "indices",
            MappingProxyType({token: index for index, token in enumerate(self.tokens)}),
        )

    @property
    def digest(self) -> str:
        return sha256(
            json.dumps(self.tokens, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def encode(self, text: str) -> tuple[int, ...]:
        unknown = sorted(set(text) - self.indices.keys())
        if unknown:
            raise ValueError(f"Tokens outside training vocabulary: {unknown!r}")
        return tuple(self.indices[token] for token in text)


def build_vocabulary(pages: Iterable[PageRecord]) -> Vocabulary:
    tokens: set[str] = set()
    for page in pages:
        if page.split != "train" or not page.annotated:
            raise ValueError(
                f"Vocabulary source must be annotated training data: {page.page_id}/{page.split}"
            )
        tokens.update(token for line in page.lines for token in line.text)
        tokens.update(character.token for character in page.characters)
    return Vocabulary(tuple(sorted(tokens)))


def read_vocabulary(path: Path) -> Vocabulary:
    item = object_mapping(json.loads(path.read_text()), str(path))
    vocabulary = Vocabulary(
        tuple(text_value(value, "token") for value in object_list(item["tokens"], "tokens"))
    )
    if vocabulary.digest != item["sha256"]:
        raise ValueError(f"Vocabulary hash mismatch: {path}")
    return vocabulary
