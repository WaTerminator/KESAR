"""Image decoding and the shared preprocessing identity."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from kesar.geometry import RGBImage

PREPROCESSING_VERSION = "reference-short768-craft32-gray713-225-resize96-v3"


def pixel_sha256(pixels: RGBImage) -> str:
    height, width = pixels.shape[:2]
    digest = sha256(f"RGB:{width}:{height}\0".encode("ascii"))
    digest.update(pixels.tobytes())
    return digest.hexdigest()


def _decode(image: Image.Image, path: str) -> RGBImage:
    image.load()
    # Coordinates refer to stored pixels; implicit EXIF rotation is forbidden.
    if image.getexif().get(274) not in (None, 1):
        raise ValueError(f"Image has nontrivial EXIF orientation: {path}")
    return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def read_rgb(path: str) -> RGBImage:
    with Image.open(path) as image:
        return _decode(image, path)


def read_hashed_rgb(path: Path) -> tuple[RGBImage, str]:
    """Decode and hash the same bytes even if the source path is replaced."""
    data = path.read_bytes()
    with Image.open(BytesIO(data)) as image:
        return _decode(image, str(path)), sha256(data).hexdigest()
