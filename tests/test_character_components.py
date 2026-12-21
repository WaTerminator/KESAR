"""Check candidate extents against actual OpenCV morphology, including borders."""

import cv2
import numpy as np
import pytest

from kesar.inference.polygons import (
    _dilated_component,
    character_boxes,
    seeded_character_boxes,
)
from kesar.types import Box


@pytest.mark.parametrize("minimum_area", [1, 9])
def test_character_extents_match_opencv_dilation(minimum_area: int) -> None:
    generator = np.random.default_rng(42)
    maps = [np.zeros((63, 79), dtype=np.float32), np.ones((63, 79), dtype=np.float32)]
    for size in range(1, 20):
        region = (generator.random((63, 79)) > 0.98).astype(np.float32)
        # Edge components exercise clipping and both kernel parities.
        region[:size, :size] = 1
        region[-size:, -size:] = 1
        region[25 : 25 + size, 30 : 32 + size] = 1
        maps.append(region)
    for region in maps:
        count, labels, statistics, _ = cv2.connectedComponentsWithStats(
            np.asarray(region > 0.45, dtype=np.uint8), connectivity=4
        )
        expected: list[Box] = []
        for component in range(1, count):
            area = int(statistics[component, cv2.CC_STAT_AREA])
            if area < minimum_area:
                continue
            x, y, width, height = (int(value) for value in statistics[component, :4])
            mask = np.asarray(labels == component, dtype=np.uint8) * 255
            dilated = _dilated_component(mask, area, (x, y, width, height))
            rows, columns = np.nonzero(dilated)
            expected.append(
                Box(
                    float(columns.min()),
                    float(rows.min()),
                    float(columns.max() + 1),
                    float(rows.max() + 1),
                )
            )
        assert character_boxes(region, 0.45, minimum_area) == tuple(
            sorted(expected, key=lambda box: (box.center[1], box.center[0]))
        )


def test_confident_cores_split_touching_characters_without_changing_isolated_components() -> None:
    region = np.zeros((60, 50), dtype=np.float32)
    region[2:14, 5:17] = 0.9
    region[20:32, 5:17] = 0.9
    region[13:21, 10:12] = 0.5
    region[40:50, 30:40] = 0.5
    original = region.copy()
    baseline = character_boxes(region, 0.45, 9)
    seeded = seeded_character_boxes(region, 0.45, 0.6, 9)
    assert len(baseline) == 2 and len(seeded) == 3
    assert seeded[-1] == baseline[-1]
    assert seeded[0].center[1] < 16 < seeded[1].center[1]
    assert np.array_equal(region, original)


def test_seeded_decoding_preserves_component_when_a_partition_is_too_small() -> None:
    region = np.zeros((20, 20), dtype=np.float32)
    region[2:12, 3:13] = 0.9
    region[12, 7] = 0.5
    region[13, 7] = 0.9
    assert seeded_character_boxes(region, 0.45, 0.6, 9) == character_boxes(region, 0.45, 9)


@pytest.mark.parametrize("threshold,core_threshold", [(0.6, 0.45), (0.6, 0.6)])
def test_seeded_decoding_rejects_unordered_thresholds(
    threshold: float, core_threshold: float
) -> None:
    with pytest.raises(ValueError, match="ordered thresholds"):
        seeded_character_boxes(np.ones((10, 10), dtype=np.float32), threshold, core_threshold, 9)
