"""Choose small, non-overlapping OSR problems between direct transcript matches."""

from typing import NamedTuple

from kesar.reasoning.matching import lcs_anchors


class Window(NamedTuple):
    """Half-open slices in the original proposal and transcript sequences."""

    box_start: int
    box_stop: int
    text_start: int
    text_stop: int


def local_windows(
    predicted: tuple[int, ...], target: tuple[int, ...], max_fragments: int
) -> tuple[Window, ...]:
    """Preserve equal-length gaps and restrict repairs to at most six target characters.

    A missing character can lie between two consecutive correct predictions. If
    the gap alone cannot be partitioned, include the minimum adjacent context
    needed for a feasible split or merge. Use the left anchor first on ties.
    A shared anchor can only be spent once. Unrepairable gaps retain their boxes.
    """
    if max_fragments < 1:
        raise ValueError("max_fragments must be positive")
    matches = lcs_anchors(predicted, target)
    windows: list[Window] = []
    first_box = first_text = 0
    for i in range(len(matches) + 1):
        last_box = matches[i].prediction if i < len(matches) else len(predicted)
        last_text = matches[i].target if i < len(matches) else len(target)
        boxes, chars = last_box - first_box, last_text - first_text
        if boxes != chars:
            can_left = first_box > 0 and (not windows or windows[-1].box_stop < first_box)
            can_right = i < len(matches)
            for left, right in ((0, 0), (1, 0), (0, 1), (1, 1)):
                if (left and not can_left) or (right and not can_right):
                    continue
                length = chars + left + right
                fragments = 2 * (boxes + left + right)
                if 1 <= length <= 6 and length <= fragments <= max_fragments * length:
                    windows.append(
                        Window(
                            first_box - left, last_box + right, first_text - left, last_text + right
                        )
                    )
                    break
        first_box, first_text = last_box + 1, last_text + 1
    return tuple(windows)
