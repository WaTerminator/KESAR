"""Public inference interfaces."""

from kesar.inference.characters import character_candidates, score_characters
from kesar.inference.config import INITIAL_DECODE, DecodeConfig, InferenceProfile, read_profile
from kesar.inference.lines import DetectedLine, decode_lines
from kesar.inference.page import predict_page
from kesar.inference.scores import PageScores
from kesar.inference.segmentation import segment_image

__all__ = [
    "DecodeConfig",
    "INITIAL_DECODE",
    "InferenceProfile",
    "read_profile",
    "PageScores",
    "segment_image",
    "DetectedLine",
    "decode_lines",
    "character_candidates",
    "score_characters",
    "predict_page",
]
