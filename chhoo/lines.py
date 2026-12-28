"""Measure points on a line graph. A point must look like the other points of its line."""
from __future__ import annotations

import cv2
import numpy as np

from chhoo.axis import Spot

WINDOW = 0.2  # part of the category space searched on each side of a category
MAX_SHIFT = 0.06  # part of the category space a point may sit away from its category
MARKER_RATIO = 1.6  # a marker is at least this much thicker than the line
MAX_SIZE_CHANGE = 0.25  # compared with the other points of the line
MIN_LINE_SEEN = 0.8  # part of the line next to the point that must be visible


def _thickness_between(depth: np.ndarray, columns: list[float], spacing: float) -> float:
    """Half the line thickness, measured away from the points."""
    middles = [depth[:, round(x + 0.35 * spacing):round(x + 0.65 * spacing)].max(axis=0) for x in columns[:-1]]
    seen = np.concatenate(middles)
    return float(np.median(seen[seen > 0])) if (seen > 0).any() else 0.0


def _off_centre(mask: np.ndarray, x: float, y: float) -> float:
    """How far the middle of the marker is from y. Not zero for a triangle."""
    column = mask[:, round(x)]
    first = last = round(y)
    while first > 0 and column[first - 1]:
        first -= 1
    while last < len(column) - 1 and column[last + 1]:
        last += 1
    return abs((first + last) / 2 - y)


def _find_point(depth: np.ndarray, x: float, spacing: float) -> tuple[float, float, float] | None:
    """(x, y, half size) of the thickest spot near the category."""
    first = max(0, round(x - WINDOW * spacing))
    area = depth[:, first:round(x + WINDOW * spacing) + 1]
    if not area.size or area.max() == 0:
        return None
    ys, xs = np.nonzero(area >= area.max() - 0.5)
    if np.ptp(xs) > 2 * area.max() + 2 or np.ptp(ys) > 2 * area.max() + 2:
        return None  # more than one equally thick spot
    return first + float(xs.mean()), float(ys.mean()), float(area.max())


def _line_is_seen(mask: np.ndarray, x: float, spacing: float, sides: tuple[int, ...]) -> bool:
    for side in sides:
        ends = sorted((x, x + side * 0.3 * spacing))
        if mask[:, round(ends[0]):round(ends[1])].any(axis=0).mean() < MIN_LINE_SEEN:
            return False
    return True


def _check_line(mask: np.ndarray, columns: list[float], spacing: float) -> list[Spot]:
    depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    points = [_find_point(depth, x, spacing) for x in columns]
    sizes = [point[2] for point in points if point]
    thickness = _thickness_between(depth, columns, spacing)
    if not sizes or np.median(sizes) < MARKER_RATIO * max(thickness, 1):
        return [Spot(None, "The points on this line are not marked clearly enough to measure.")] * len(columns)
    usual, results = float(np.median(sizes)), []
    for index, (x, point) in enumerate(zip(columns, points)):
        sides = tuple(side for side, exists in ((-1, index > 0), (1, index < len(columns) - 1)) if exists)
        if point is None:
            results.append(Spot(None, "No single point was found here."))
        elif abs(point[2] - usual) > MAX_SIZE_CHANGE * usual:
            results.append(Spot(None, "This point does not look like the others, so something may cover it."))
        elif abs(point[0] - x) > MAX_SHIFT * spacing + 2:
            results.append(Spot(None, "The point is not above its category name."))
        elif not _line_is_seen(mask, x, spacing, sides):
            results.append(Spot(None, "The line next to this point is covered."))
        else:
            results.append(Spot(point[1], "", _off_centre(mask, point[0], point[1]), point[0] - point[2], point[0] + point[2]))
    return results


def measure_points(masks: dict[str, np.ndarray], columns: list[float],
                   spacing: float) -> dict[tuple[str, int], Spot]:
    """(series, category number) -> the measured point."""
    return {(name, index): result for name, mask in masks.items()
            for index, result in enumerate(_check_line(mask, columns, spacing))}
