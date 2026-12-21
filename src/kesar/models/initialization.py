"""Explicit random or ImageNet initialization choices."""

from enum import StrEnum


class Initialization(StrEnum):
    RANDOM = "random"
    IMAGENET = "imagenet"
