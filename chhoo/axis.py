"""Find the value axis and the category positions. When anything does not fit, refuse."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chhoo.ocr import Text, find_name
from chhoo.parsing import parse_number

MIN_TICKS = 3
MAX_UNEVEN = 0.015  # of the axis height: how far an axis number may sit from its place
MIN_UNEVEN_PIXELS = 3.0
LABEL_REACH = 2.0  # text heights between a printed number and its bar or point
LINE_CONTRAST = 4.0  # grey levels: weakest grid line or tick mark we use
LINE_PRESENT = 0.3  # part of the width a grid line must cover
MAX_CATEGORY_SHIFT = 0.1  # of the space between two categories
MIN_NAMES_FOUND = 0.6
DIFFERENT = "The OCR tool and Patram read different numbers on the value axis."
SURE_PIXELS, UNSURE_PIXELS = 1.0, 2.0  # error with and without grid lines or tick marks


class CannotMeasure(ValueError):
    """The graph or one value cannot be measured safely. The text says why."""


@dataclass(frozen=True)
class Spot:
    """One measured bar top or point, or the reason why there is none."""
    row: float | None
    reason: str = ""
    error: float = 0.0  # extra pixels of doubt, for a soft edge
    left: float = 0.0  # sides of the bar or marker
    right: float = 0.0


@dataclass(frozen=True)
class ValueAxis:
    slope: float  # pixels per unit; negative, because pixels count downwards
    start: float  # pixel row of the value 0
    ticks: tuple[float, ...]  # low to high
    right: float  # right edge of the axis numbers
    error: float  # pixels

    def row(self, value: float) -> float:
        return self.start + self.slope * value

    def value(self, row: float) -> float:
        return (row - self.start) / self.slope

    @property
    def top(self) -> float:
        return self.row(self.ticks[-1])

    @property
    def bottom(self) -> float:
        return self.row(self.ticks[0])

    @property
    def range(self) -> float:
        return self.ticks[-1] - self.ticks[0]


def _columns_of_numbers(texts: list[Text], edge: str = "right") -> list[list[tuple[Text, float]]]:
    """Groups of three or more numbers whose right (or left) edges line up, from left to right."""
    numbers = [(t, n) for t in texts if (n := parse_number(t.text)) is not None]
    groups = []
    for anchor, _ in sorted(numbers, key=lambda item: getattr(item[0], edge)):
        group = [(t, n) for t, n in numbers if abs(getattr(t, edge) - getattr(anchor, edge)) <= 0.6 * anchor.height]
        if len(group) >= MIN_TICKS and not any(set(group) & set(old) for old in groups):
            groups.append(group)
    return groups


def _fit(numbers: list[float], rows: list[float]) -> tuple[float, float]:
    """Straight line through the axis numbers. Refuse an uneven axis."""
    if len(set(numbers)) != len(numbers):
        raise CannotMeasure("An axis number appears twice.")
    slope, start = np.polyfit(numbers, rows, 1)
    allowed = max(MIN_UNEVEN_PIXELS, MAX_UNEVEN * (max(rows) - min(rows)))
    if slope >= 0 or np.abs(np.polyval((slope, start), numbers) - rows).max() > allowed:
        raise CannotMeasure("The numbers on the value axis are not evenly spaced.")
    return float(slope), float(start)


def _line_strength(grey: np.ndarray, left: int) -> np.ndarray:
    """For every row, the part of its pixels that are darker than just above and below."""
    area = grey[:, left:].astype(float)
    dark = np.minimum(np.roll(area, 4, axis=0), np.roll(area, -4, axis=0)) - area
    dark[:4] = dark[-4:] = 0
    return (dark > LINE_CONTRAST).mean(axis=1)


def _tick_strength(grey: np.ndarray, left: int, height: float) -> np.ndarray:
    """The same, only for the few pixels between the numbers and the axis line."""
    strip = grey[:, left:left + max(4, round(2 * height))].astype(float)
    upright = np.minimum(np.roll(strip, 4, axis=1), np.roll(strip, -4, axis=1)) - strip > LINE_CONTRAST
    axis_columns = np.nonzero(upright.mean(axis=0) > 0.5)[0]
    if not len(axis_columns) or axis_columns[0] < 5:
        return np.zeros(len(grey))
    return _line_strength(grey[:, :left + int(axis_columns[0]) - 1], left + int(axis_columns[0]) - 5)


def _snap(strength: np.ndarray, row: float, reach: float) -> float | None:
    """The exact row of the grid line or tick mark next to an axis number."""
    first, last = max(0, round(row - reach)), min(len(strength), round(row + reach) + 1)
    near = strength[first:last]
    if not len(near) or near.max() < LINE_PRESENT:
        return None
    strong = np.where(near >= 0.7 * near.max(), near, 0)
    peak = int(near.argmax())
    weights = strong * (np.abs(np.arange(len(near)) - peak) <= 3)
    return first + float((weights * np.arange(len(near))).sum() / weights.sum())


def find_value_axis(grey: np.ndarray, texts: list[Text], patram_ticks: tuple[float, ...]) -> ValueAxis:
    columns = _columns_of_numbers(texts)
    if not columns:
        raise CannotMeasure("No value axis with printed numbers was found.")
    column = columns[0]
    others = [other for other in [*columns[1:], *_columns_of_numbers(texts, "left")] if not set(other) & set(column)]
    numbers = [number for _, number in column]
    if len(patram_ticks) < MIN_TICKS or not set(numbers) <= set(patram_ticks):
        raise CannotMeasure(DIFFERENT)
    slope, start = _fit(numbers, [text.y for text, _ in column])
    if any(_is_other_axis(other, slope, start) for other in others):
        raise CannotMeasure("The graph has two value axes.")
    left, height = int(max(t.right for t, _ in column)) + 2, float(np.median([t.height for t, _ in column]))
    strength = np.maximum(_line_strength(grey, left), _tick_strength(grey, left, height))
    ticks = tuple(sorted(set(patram_ticks)))
    snapped = [(n, row) for n in ticks if (row := _snap(strength, start + slope * n, 0.35 * height)) is not None]
    if set(ticks) - set(numbers) - {n for n, _ in snapped}:
        raise CannotMeasure(DIFFERENT)  # a number the OCR tool missed needs a grid line or tick mark
    if len(snapped) >= MIN_TICKS:
        slope, start = _fit([n for n, _ in snapped], [row for _, row in snapped])
        return ValueAxis(slope, start, ticks, left, SURE_PIXELS)
    return ValueAxis(slope, start, ticks, left, UNSURE_PIXELS)


def _is_other_axis(column: list[tuple[Text, float]], slope: float, start: float) -> bool:
    """Evenly spaced numbers on a different scale. Numbers printed at the bars follow the first axis."""
    if all(abs(start + slope * number - text.y) <= LABEL_REACH * text.height for text, number in column):
        return False
    try:
        _fit([number for _, number in column], [text.y for text, _ in column])
    except CannotMeasure:
        return False
    return True


def find_category_columns(texts: list[Text], names: tuple[str, ...], axis: ValueAxis) -> tuple[list[float], float, set[int]]:
    """(x of every category, space between them, numbers of the names really found).

    Names must stand in one evenly spaced row.
    """
    below = [text for text in texts if text.y > axis.bottom and text.right > axis.right]
    found = [(index, spots[0]) for index, name in enumerate(names) if len(spots := find_name(below, name)) == 1]
    if len(names) < 2 or len(found) < max(2, MIN_NAMES_FOUND * len(names)):
        raise CannotMeasure("The category names were not found under the graph.")
    rows = [spot.y for _, spot in found]
    if max(rows) - min(rows) > max(spot.height for _, spot in found):
        raise CannotMeasure("The category names are not in one row.")
    places, xs = [index for index, _ in found], [spot.x for _, spot in found]
    spacing, start = np.polyfit(places, xs, 1)
    if spacing <= 0 or np.abs(np.polyval((spacing, start), places) - xs).max() > MAX_CATEGORY_SHIFT * spacing:
        raise CannotMeasure("The category names are not evenly spaced or not in Patram's order.")
    return [float(start + spacing * index) for index in range(len(names))], float(spacing), set(places)
