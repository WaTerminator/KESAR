import numpy as np

from kesar.inference.config import INITIAL_DECODE
from kesar.inference.lines import decode_lines
from kesar.inference.polygons import _line_labels


def test_weak_extent_preserves_a_line_without_a_second_confident_core() -> None:
    text = np.zeros((24, 48), dtype=np.float32)
    affinity = np.zeros_like(text)
    text[8:14, 4:14] = 0.9
    text[9:13, 14:30] = 0.3
    affinity[9:13, 14:30] = 0.3
    original = (text.copy(), affinity.copy())
    labels = _line_labels(text, affinity, 0.5, 0.55, 0.36)
    np.testing.assert_array_equal(labels > 0, text > 0)
    assert labels[10, 8] == labels[10, 28] > 0
    for actual, expected in zip((text, affinity), original):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(labels, _line_labels(text, affinity, 0.5, 0.55, 0.36))
    # Weak support cannot invent a line without a high region peak.
    assert not _line_labels(text * 0.5, affinity, 0.5, 0.55, 0.36).any()


def test_weak_bridge_keeps_parallel_lines_separate_but_preserves_strong_links() -> None:
    text = np.zeros((28, 48), dtype=np.float32)
    affinity = np.zeros_like(text)
    text[4:10, 4:40] = 0.9
    text[18:24, 4:40] = 0.9
    text[10:18, 20:22] = 0.3
    affinity[10:18, 20:22] = 0.3
    labels = _line_labels(text, affinity, 0.5, 0.55, 0.36)
    assert labels[6, 8] != labels[20, 8]
    assert labels[6, 8] > 0 and labels[20, 8] > 0
    assert len(decode_lines(np.stack((text.T, affinity.T)), INITIAL_DECODE)) == 2
    affinity[10:18, 20:22] = 0.4
    strong = _line_labels(text, affinity, 0.5, 0.55, 0.36)
    assert strong[6, 8] == strong[20, 8] > 0


def test_weak_bridge_joins_serial_cores_only_when_transverse_extents_overlap() -> None:
    text = np.zeros((28, 48), dtype=np.float32)
    affinity = np.zeros_like(text)
    text[8:14, 4:18] = 0.9
    text[10:16, 26:40] = 0.9
    text[11:13, 18:26] = 0.3
    affinity[11:13, 18:26] = 0.3
    labels = _line_labels(text, affinity, 0.5, 0.55, 0.36)
    assert labels[10, 8] == labels[12, 32] > 0
    assert len(decode_lines(np.stack((text.T, affinity.T)), INITIAL_DECODE)) == 1
    text[10:16, 26:40] = 0
    text[18:24, 26:40] = 0.9
    text[11:20, 25:27] = 0.3
    affinity[11:20, 25:27] = 0.3
    separate = _line_labels(text, affinity, 0.5, 0.55, 0.36)
    assert separate[10, 8] != separate[20, 32]
    assert separate[10, 8] > 0 and separate[20, 32] > 0
