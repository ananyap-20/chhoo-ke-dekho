"""Measure bar tops. A real top is straight across the full bar, with open background above it."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chhoo.axis import CannotMeasure, Spot, ValueAxis
from chhoo.colours import MARK_WIDTH, distance
from chhoo.ocr import Text

MIN_WIDTH, MIN_HEIGHT = 5, 4  # pixels
FOOT_REACH = 6  # pixels: a bar must stand this close to the bottom line
EDGE_TRIM = 0.06  # part of the width ignored on each side, because corners are soft
MAX_TOP_BEND = 2.0  # pixels between the highest and lowest part of a straight top
OUTLINE_REACH = 8  # pixels above the colour where the background must start
OPEN_COLOUR = 5.0  # largest colour distance to the real background; paper or a legend box differs a little more
LEGEND_MARGIN = 1.2  # text heights around the legend names where no bar top is trusted
SHARP_GAP = 3  # pixels between the bar colour and the background at a sharp top
MIN_OPEN = 0.6  # part of the top with background above; a printed number may cover the rest
MAX_WIDTH_CHANGE, MAX_PLACE_CHANGE = 0.12, 0.15  # compared with the other bars of the series
MIN_OUTLINE_CONTRAST = 15.0


@dataclass(frozen=True)
class Bar:
    left: int
    right: int
    row: float  # the measured top
    outline: float  # how much the line at the top stands out from the bar and the background
    problem: str = ""
    softness: float = 0.0  # extra pixels of doubt when the top edge is blurred


def _standing_parts(mask: np.ndarray, foot: float) -> list[np.ndarray]:
    """Connected areas of the series colour that stand on the zero or bottom line. Bars below zero are left out."""
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    return [labels == i for i in range(1, count)
            if stats[i, cv2.CC_STAT_WIDTH] >= MIN_WIDTH and stats[i, cv2.CC_STAT_HEIGHT] >= MIN_HEIGHT
            and stats[i, cv2.CC_STAT_TOP] <= foot - MIN_HEIGHT
            and abs(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] - foot) <= FOOT_REACH]


def _row_backgrounds(lab: np.ndarray, occupied: np.ndarray, axis: ValueAxis) -> np.ndarray:
    """The background colour of every row, taken between the bars. Grid lines count as background."""
    free = ~occupied
    free[:round(axis.right) + 4] = False
    area = lab[:, free]
    if area.shape[1] < MIN_WIDTH:
        raise CannotMeasure("There is no free background between the bars.")
    return np.median(area, axis=1)


def _measure(part: np.ndarray, lab: np.ndarray, backgrounds: np.ndarray) -> Bar:
    columns = np.nonzero(part.any(axis=0))[0]
    left, right = int(columns[0]), int(columns[-1])
    trim = max(2, round(EDGE_TRIM * (right - left)))
    inner = np.arange(left + trim, right - trim + 1)
    tops = part[:, inner].argmax(axis=0)
    if len(inner) < 2 or np.ptp(tops) > MAX_TOP_BEND:
        return Bar(left, right, 0, 0, "The top of this bar is covered, curved or partly missing.")
    top = int(np.median(tops))
    rows = np.arange(top - 1, max(0, top - 1 - OUTLINE_REACH), -1)
    above = lab[rows][:, inner]
    is_open = distance(above, backgrounds[rows][:, None, :]) <= OPEN_COLOUR
    if not len(rows) or (is_open.any(axis=0)).mean() < MIN_OPEN:
        return Bar(left, right, 0, 0, "Something covers the area just above this bar.")
    open_rows = is_open.mean(axis=1) >= MIN_OPEN
    if not (open_rows[:-1] & open_rows[1:]).any():
        return Bar(left, right, 0, 0, "Something covers the area just above this bar.")
    gap = int(open_rows.argmax())
    lightest_edge = min(np.median(lab[top + 3, inner, 0]), backgrounds[max(0, top - gap - 1), 0])
    outline = float(lightest_edge - np.median(lab[max(0, top - gap - 1):top + 2, inner, 0].min(axis=0)))
    if outline < MIN_OUTLINE_CONTRAST:
        return Bar(left, right, top - 0.5, outline, softness=gap / 4)  # no outline: the colour itself ends at the top
    return Bar(left, right, top - gap / 2 - 0.5, outline, softness=max(0, gap - SHARP_GAP) / 2)


def _touches_legend(bar: Bar, legend: list[Text]) -> bool:
    if not legend:
        return False
    margin = LEGEND_MARGIN * max(name.height for name in legend)
    top, bottom = min(n.top for n in legend) - margin, max(n.bottom for n in legend) + margin
    left = min(n.left for n in legend) - (MARK_WIDTH + LEGEND_MARGIN) * margin / LEGEND_MARGIN
    return bar.right >= left and bar.left <= max(n.right for n in legend) + margin and top <= bar.row <= bottom


def _odd_one_out(bar: Bar, offset: float, typical: tuple[float, float, float], spacing: float) -> str:
    width, usual_offset, usual_outline = typical
    if abs((bar.right - bar.left) - width) > max(2, MAX_WIDTH_CHANGE * width):
        return "This bar is not as wide as the others, so something may cover it."
    if abs(offset - usual_offset) > MAX_PLACE_CHANGE * spacing:
        return "This bar is not in its usual place."
    if usual_outline > MIN_OUTLINE_CONTRAST and bar.outline < usual_outline / 2:
        return "The line at the top of this bar is missing, so the top may be covered."
    return ""


def _top(bar: Bar) -> Spot:
    return Spot(bar.row, error=bar.softness, left=bar.left, right=bar.right)


def measure_bars(lab: np.ndarray, masks: dict[str, np.ndarray], axis: ValueAxis, columns: list[float],
                 spacing: float, legend: list[Text]) -> dict[tuple[str, int], Spot]:
    """(series, category number) -> the measured top."""
    foot = axis.row(0) if axis.ticks[0] <= 0 <= axis.ticks[-1] else axis.bottom
    parts = {name: _standing_parts(mask, foot) for name, mask in masks.items()}
    occupied = np.zeros(lab.shape[1], bool)
    for mask in masks.values():
        occupied |= mask.sum(axis=0) > MIN_HEIGHT
    occupied = np.convolve(occupied, np.ones(9), mode="same") > 0
    backgrounds = _row_backgrounds(lab, occupied, axis)
    results = {}
    for name, areas in parts.items():
        bars = [_measure(area, lab, backgrounds) for area in areas]
        near = {i: [b for b in bars if abs((b.left + b.right) / 2 - x) <= spacing / 2] for i, x in enumerate(columns)}
        single = {i: found[0] for i, found in near.items() if len(found) == 1}
        if not single:
            results.update({(name, i): Spot(None, "No bar was found here.") for i in near})
            continue
        offsets = {i: (b.left + b.right) / 2 - columns[i] for i, b in single.items()}
        typical = (float(np.median([b.right - b.left for b in single.values()])), float(np.median(list(offsets.values()))),
                   float(np.median([b.outline for b in single.values() if not b.problem] or [0])))
        for i in near:
            if i not in single:
                results[(name, i)] = Spot(None, "No single bar was found here." if near[i] else "No bar was found here.")
                continue
            if not single[i].problem and _touches_legend(single[i], legend):
                results[(name, i)] = Spot(None, "The legend is too close to the top of this bar.")
                continue
            problem = single[i].problem or _odd_one_out(single[i], offsets[i], typical, spacing)
            results[(name, i)] = Spot(None, problem) if problem else _top(single[i])
    return results
