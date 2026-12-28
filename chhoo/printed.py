"""Numbers printed at the bars or points. Used only where the pixels cannot be measured.

Patram reads the number. The OCR tool must read the same number at the same bar or point. Two more things must fit:
the label stands at one bar only, and the printed numbers agree with the heights of the bars. The second one catches
labels at the wrong bar, and mistakes that Patram and the OCR tool share.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from PIL import Image

from chhoo.axis import CannotMeasure, Spot, ValueAxis, find_category_columns
from chhoo.bars import measure_bars
from chhoo.colours import background_colour, main_colour, series_colours, series_masks, to_lab
from chhoo.lines import measure_points
from chhoo.ocr import ReadText, Text, find_name, read_twice
from chhoo.parsing import WholeReading, parse_number
from chhoo.straighten import straighten

SIDE_REACH = 0.35  # of the bar width: how far the middle of a label may sit from the middle of its bar
GAP_ABOVE, GAP_INTO = 1.0, 0.3  # text heights between a label and its bar or point
MIN_LABELS = 4  # fewer numbers cannot be compared with the heights
MIN_HEIGHT_SPREAD = 20  # pixels between the lowest and highest bar top
HEIGHT_PIXELS, HEIGHT_PART = 3.0, 0.02  # how far a bar top may be from the place its number asks for
RIVAL_REACH = 2  # times the allowed height error: another number or bar this close could be swapped with this one
MIN_AGREE = 0.8  # part of the labels that must fit the heights, else none is used
FOOT_ROWS = 3.5  # text heights above the names where the colour of a single series is looked for
MIN_FOOT_SIZE = 5  # pixels
RING_GAP = 7  # pixels: largest hole in a marker that is filled

Key = tuple[str, int]  # series, category number


@dataclass(frozen=True)
class Mark:
    """A bar top or a point."""
    left: float
    right: float
    row: float  # the exact height
    bottom: float  # lower edge; the same as `row` for a bar

    @property
    def x(self) -> float:
        return (self.left + self.right) / 2

    @property
    def middle(self) -> float:
        return (self.row + self.bottom) / 2


def _frame(texts: list[Text], names: tuple[str, ...]) -> ValueAxis:
    """A stand-in axis that counts pixels: from the top of the picture down to the category names."""
    spots = [(index, spot) for index, name in enumerate(names) for spot in find_name(texts, name)]
    rows = [[(i, s) for i, s in spots if abs(s.y - anchor.y) <= anchor.height / 2] for _, anchor in spots]
    if not rows:
        raise CannotMeasure("The category names were not found under the graph.")
    names_in = [len({index for index, _ in row}) for row in rows]
    best = [row for row, count in zip(rows, names_in) if count == max(names_in)]
    top = min(spot.top for _, spot in best[0])
    if any(abs(min(spot.top for _, spot in row) - top) > best[0][0][1].height for row in best):
        raise CannotMeasure("The category names stand in more than one place.")
    return ValueAxis(-1.0, top - 1, (0.0, float(top - 1)), 0.0, 0.0)


def _foot(masks: dict[str, np.ndarray], frame: ValueAxis) -> float:
    """The row where most bars stand."""
    bottoms = [np.nonzero(column)[0][-1] for mask in masks.values()
               for column in mask[:round(frame.bottom)].T if column.sum() >= MIN_FOOT_SIZE]
    if not bottoms:
        raise CannotMeasure("No bars were found.")
    return float(np.bincount(bottoms).argmax()) + 1


def _filled(mask: np.ndarray) -> np.ndarray:
    """Fill the inside of ring markers and double lines."""
    kernel = np.ones((RING_GAP, RING_GAP), np.uint8)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0


def _bar_colour(lab: np.ndarray, frame: ValueAxis, columns: list[float], height: float) -> np.ndarray:
    rows = slice(max(0, round(frame.bottom - FOOT_ROWS * height)), round(frame.bottom))
    area = np.concatenate([lab[rows, max(0, round(x) - 3):round(x) + 4].reshape(-1, 3) for x in columns])
    found = main_colour(area, background_colour(lab, frame), np.zeros(3, dtype=np.float32))
    if found is None:
        raise CannotMeasure("The colour of the bars was not found.")
    return found[0]


def find_marks(image: Image.Image, whole: WholeReading, texts: list[Text]) -> tuple[dict[Key, Mark], set[int]]:
    """(every bar top or point that is clearly seen, numbers of the category names that were found)."""
    lab, is_bar = to_lab(np.asarray(image.convert("RGB"))), whole.graph_type == "bar"
    frame = _frame(texts, whole.categories)
    columns, spacing, found = find_category_columns(texts, whole.categories, frame)
    frame = ValueAxis(-1.0, frame.start, frame.ticks, max(0.0, columns[0] - 0.7 * spacing), 0.0)
    if is_bar and len(whole.series) == 1:
        height = float(np.median([text.height for text in texts]))
        colours, legend = {whole.series[0]: [_bar_colour(lab, frame, columns, height)]}, []
    else:
        colours, legend = series_colours(lab, texts, whole.series, frame, columns, is_bar)
    masks = series_masks(lab, colours, legend, frame)
    if is_bar:
        foot = _foot(masks, frame)
        frame = ValueAxis(-1.0, foot, (0.0, foot), frame.right, 0.0)
        spots = measure_bars(lab, masks, frame, columns, spacing, legend)
    else:
        spots = measure_points({name: _filled(mask) for name, mask in masks.items()}, columns, spacing)
        if len(whole.series) > 1:
            _refuse_unseen_points(spots, texts, columns, spacing, frame.bottom)
    return {key: _mark(spot, is_bar) for key, spot in spots.items() if spot.row is not None}, found


def _refuse_unseen_points(spots: dict[Key, Spot], texts: list[Text], columns: list[float], spacing: float,
                          bottom: float) -> None:
    """With several lines, a label near an unseen point could be taken for a label of another line.
    A category without any printed number has no label to confuse."""
    for index, x in enumerate(columns):
        has_number = any(abs(t.x - x) < spacing / 2 and t.y < bottom and parse_number(t.text) is not None for t in texts)
        if has_number and any(spot.row is None for (_, i), spot in spots.items() if i == index):
            raise CannotMeasure("Not every point of the lines was found, so the printed numbers cannot be matched.")


def _mark(spot: Spot, is_bar: bool) -> Mark:
    half = 0 if is_bar else (spot.right - spot.left) / 2
    return Mark(spot.left, spot.right, spot.row - half, spot.row + half) if half else Mark(spot.left, spot.right, spot.row, spot.row)


def _is_at(label: Text, mark: Mark, above_only: bool) -> bool:
    reach = max(SIDE_REACH * (mark.right - mark.left), 0 if above_only else 0.5 * label.height)
    if abs(label.x - mark.x) > reach:
        return False
    gaps = [mark.row - label.bottom] if above_only else [mark.row - label.bottom, label.top - mark.bottom]
    return any(-GAP_INTO * label.height <= gap <= GAP_ABOVE * label.height for gap in gaps)


def match_labels(texts: list[Text], marks: dict[Key, Mark], above_only: bool) -> dict[Key, float]:
    """Numbers that stand at exactly one bar, where that bar has exactly one text."""
    texts_at = {key: [t for t in texts if _is_at(t, mark, above_only)] for key, mark in marks.items()}
    marks_at = {id(t): sum(any(t is other for other in found) for found in texts_at.values()) for t in texts}
    single = {key: found[0] for key, found in texts_at.items() if len(found) == 1 and marks_at[id(found[0])] == 1}
    numbers = {key: (number, _decimals(label.text)) for key, label in single.items()
               if (number := parse_number(label.text)) is not None}
    most = max((decimals for _, decimals in numbers.values()), default=0)
    return {key: number for key, (number, decimals) in numbers.items() if decimals == most}


def _decimals(text: str) -> int:
    """Digits after the point. The OCR tool sometimes loses the last digit: 29.1 becomes "29." or "29".
    So a number with fewer decimals than the others is not used, and one that ends in a point never is."""
    if text.strip().endswith("."):
        return -1
    found = re.search(r"\.(\d+)", text)
    return len(found[1]) if found else 0


def fits_the_heights(labels: dict[Key, float], marks: dict[Key, Mark], numbers_seen: tuple[float, ...] = ()) -> dict[Key, float]:
    """Keep the numbers that lie on one common scale with the bar tops. No clear scale: keep none.
    A number is dropped too if another number of the graph, or another bar, would fit at the same height:
    two such labels could be swapped on the paper, and nobody could see it."""
    if len(labels) < MIN_LABELS:
        return {}
    numbers = np.array(list(labels.values()))
    rows = np.array([marks[key].middle for key in labels])
    if np.ptp(rows) < MIN_HEIGHT_SPREAD:
        return {}
    allowed = max(HEIGHT_PIXELS, HEIGHT_PART * float(np.ptp(rows)))
    best, scale = np.zeros(len(rows), bool), (0.0, 0.0)
    for i, j in combinations(range(len(rows)), 2):
        if (numbers[i] - numbers[j]) * (rows[i] - rows[j]) >= 0:
            continue  # a larger number must stand higher
        slope = (rows[i] - rows[j]) / (numbers[i] - numbers[j])
        fits = np.abs(rows[i] + slope * (numbers - numbers[i]) - rows) <= allowed
        if fits.sum() > best.sum():
            best, scale = fits, (slope, rows[i] - slope * numbers[i])
    if best.sum() < max(MIN_LABELS, MIN_AGREE * len(rows)) or np.ptp(rows[best]) < MIN_HEIGHT_SPREAD:
        return {}
    kept = {key: number for (key, number), fits in zip(labels.items(), best) if fits}

    def has_rival(key: Key, number: float) -> bool:
        row = marks[key].middle
        other_number = any(n != number and abs(scale[0] * n + scale[1] - row) <= RIVAL_REACH * allowed
                           for n in (*labels.values(), *numbers_seen))
        other_bar = any(other != key and labels.get(other) != number and abs(mark.middle - row) <= RIVAL_REACH * allowed
                        for other, mark in marks.items())
        return other_number or other_bar
    return {key: number for key, number in kept.items() if not has_rival(key, number)}


def read_printed(image: Image.Image, whole: WholeReading, read_text: ReadText) -> dict[tuple[str, str], float]:
    """(series, category) -> the number the OCR tool read at that bar or point. Never uses Patram's values."""
    straight, _ = straighten(image)
    texts = read_twice(straight, read_text)
    marks, found = find_marks(straight, whole, texts)
    seen = tuple(number for text in texts if (number := parse_number(text.text)) is not None)
    labels = fits_the_heights(match_labels(texts, marks, above_only=whole.graph_type == "bar"), marks, seen)
    return {(name, whole.categories[index]): number for (name, index), number in labels.items() if index in found}
