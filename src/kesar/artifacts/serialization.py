"""Validated JSON values, streaming file hashes and atomic JSON writes."""

import json
from hashlib import sha256
from pathlib import Path
from typing import cast


def object_mapping(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{context}: expected an object with string keys")
    return cast(dict[str, object], value)


def object_list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{context}: expected an array")
    return cast(list[object], value)


def text_value(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context}: expected a string")
    return value


def positive_integer(value: object, context: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{context}: expected a positive integer")
    return value


def number(value: object, context: str) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"{context}: expected a number")
    return float(cast(float | int, value))


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configuration_digest(value: object) -> str:
    """Hash the historical canonical JSON representation without changing its bytes."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    pending = path.with_name(path.name + ".writing")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    pending.replace(path)
