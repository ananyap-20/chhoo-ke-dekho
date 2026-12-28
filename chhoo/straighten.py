"""Find how much a graph is tilted, and turn it straight."""
from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

MAX_TILT = 10.0  # degrees; steeper lines are treated as data, not as axes
MAX_AXIS_DISAGREEMENT = 1.0  # degrees between flat lines and upright lines
FINE_RANGE, FINE_STEP = 1.5, 0.05  # degrees searched around the first estimate
MIN_LINE_FRACTION = 0.25  # shortest useful line, as a part of the smaller image side


def rotate(image: Image.Image, degrees: float) -> Image.Image:
    """Turn anticlockwise on a white background. The canvas grows, so nothing is cut."""
    width, height = image.size
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width, new_height = math.ceil(width * cos + height * sin), math.ceil(width * sin + height * cos)
    shift = np.array([[0, 0, (new_width - width) / 2], [0, 0, (new_height - height) / 2]])
    turned = cv2.warpAffine(np.asarray(image.convert("RGB")), matrix + shift, (new_width, new_height),
                            flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    return Image.fromarray(turned)


def _long_lines(edges: np.ndarray) -> np.ndarray:
    """Return rows of (tilt in degrees, length, 1 if upright else 0)."""
    shortest = int(MIN_LINE_FRACTION * min(edges.shape))
    found = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=80, minLineLength=shortest, maxLineGap=5)
    if found is None:
        return np.empty((0, 3))
    x1, y1, x2, y2 = found.reshape(-1, 4).astype(float).T
    angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))  # image y points down
    tilt = (angle + 45) % 90 - 45
    upright = np.abs((angle + 90) % 180 - 90) > 45
    lines = np.column_stack([tilt, np.hypot(x2 - x1, y2 - y1), upright])
    return lines[np.abs(tilt) <= MAX_TILT]


def _weighted_median(lines: np.ndarray) -> float:
    ordered = lines[np.argsort(lines[:, 0])]
    running = np.cumsum(ordered[:, 1])
    return float(ordered[np.searchsorted(running, running[-1] / 2), 0])


def _sharpness(ys: np.ndarray, xs: np.ndarray, degrees: float) -> int:
    """High when edge pixels pile up in few rows and columns, as in a straight graph."""
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    rows, columns = np.rint(ys * cos + xs * sin).astype(int), np.rint(xs * cos - ys * sin).astype(int)
    return sum(int((np.bincount(line - line.min()) ** 2).sum()) for line in (rows, columns))


def _refine(edges: np.ndarray, rough: float) -> float:
    ys, xs = np.nonzero(edges)
    angles = np.arange(rough - FINE_RANGE, rough + FINE_RANGE + FINE_STEP / 2, FINE_STEP)
    return float(max(angles, key=lambda angle: _sharpness(ys, xs, angle)))


def estimate_tilt(image: Image.Image) -> float | None:
    """Anticlockwise tilt in degrees, or None if flat and upright lines do not agree."""
    edges = cv2.Canny(np.asarray(image.convert("L")), 30, 90)
    lines = _long_lines(edges)
    flat, upright = lines[lines[:, 2] == 0], lines[lines[:, 2] == 1]
    if not len(flat) or not len(upright):
        return None
    if abs(_weighted_median(flat) - _weighted_median(upright)) > MAX_AXIS_DISAGREEMENT:
        return None
    return _refine(edges, _weighted_median(lines))


def straighten(image: Image.Image) -> tuple[Image.Image, float | None]:
    """Return (straight image, tilt that was removed). Unsure: same image and None."""
    tilt = estimate_tilt(image)
    if tilt is None:
        return image, None
    return rotate(image, -tilt), tilt
