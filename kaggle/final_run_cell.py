# Chhoo Ke Dekho: everything that is left on the GPU, in one cell. Made by build_final_cell.py, do not edit.
# Before you run it: Settings > Accelerator > GPU T4 x2, Internet on, Add-ons > Secrets > HF_TOKEN on.
# If it stops, run it again: saved work is skipped. In a new session, first add chhoo_results.zip with Add Input > Upload.
import subprocess, sys
import torch
if torch.cuda.device_count() < 2:
    raise SystemExit("Turn on 2 GPUs first: Settings > Accelerator > GPU T4 x2.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "accelerate", "einops", "bitsandbytes",
                "pypdfium2==5.16.0", "rapidocr==3.10.1", "onnxruntime==1.32.0"], check=True)
import gc
import json
import shutil
from pathlib import Path

# ---------- The project's own files ----------
FILES = {"chhoo/__init__.py": ""}
FILES['chhoo/axis.py'] = r'''"""Find the value axis and the category positions. When anything does not fit, refuse."""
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
'''
FILES['chhoo/bars.py'] = r'''"""Measure bar tops. A real top is straight across the full bar, with open background above it."""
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
'''
FILES['chhoo/benchmark.py'] = r'''"""About 50 questions from ChartQA (Masry and others, 2022), only bar and line charts.

Licence on the dataset page: GPL-3.0 (checked 27 Dec 2026). We read the questions at run time, straight from the
publisher's file, and keep only right or wrong. No question, answer or picture is copied into this project.
"""
from __future__ import annotations

import io
import json
import random
import urllib.request
import zipfile
from dataclasses import dataclass

from PIL import Image

DATASET, REVISION = "ahmed-masry/ChartQA", "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
LINK = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/ChartQA%20Dataset.zip"
FOLDER = "ChartQA Dataset/test"
KINDS = {"v_bar": "bar", "h_bar": "bar", "line": "line"}
PARTS = ("human", "augmented")  # questions written by people, and questions made from texts by a program
SEED, QUESTIONS = 20261228, 50
ALLOWED_ERROR = 0.05  # the usual rule for ChartQA: a number may be 5% off
ENDING = " Answer with one number, word or short name only."
WAIT_SECONDS, BLOCK = 60, 1 << 16


@dataclass(frozen=True)
class Question:
    id: str
    part: str
    kind: str
    image: Image.Image
    text: str
    label: str


class RemoteFile(io.RawIOBase):
    """Read parts of a large file on the web, so the 875 MB archive is not downloaded."""

    def __init__(self, link: str) -> None:
        with urllib.request.urlopen(urllib.request.Request(link, method="HEAD"), timeout=WAIT_SECONDS) as reply:
            self._size = int(reply.headers["Content-Length"])
        self._link, self._place = link, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._place

    def seek(self, offset: int, whence: int = 0) -> int:
        self._place = offset + (0, self._place, self._size)[whence]
        return self._place

    def readinto(self, buffer) -> int:
        if self._place >= self._size:
            return 0
        last = min(self._size, self._place + len(buffer)) - 1
        request = urllib.request.Request(self._link, headers={"Range": f"bytes={self._place}-{last}"})
        with urllib.request.urlopen(request, timeout=WAIT_SECONDS) as reply:
            if reply.status != 206:
                raise OSError("The server does not send parts of files.")
            content = reply.read()
        buffer[:len(content)] = content
        self._place += len(content)
        return len(content)


def open_archive() -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(LINK), BLOCK))


def choose(archive: zipfile.ZipFile, total: int = QUESTIONS, seed: int = SEED) -> list[Question]:
    """The same questions for the same seed: half from people, half from the program."""
    chosen = []
    for part in PARTS:
        questions = json.loads(archive.read(f"{FOLDER}/test_{part}.json"))
        order = random.Random(f"{seed}-{part}").sample(range(len(questions)), len(questions))
        found = 0
        for number in order:
            if found == total // len(PARTS):
                break
            question = questions[number]
            name = question["imgname"].rsplit(".", 1)[0]
            kind = KINDS.get(json.loads(archive.read(f"{FOLDER}/annotations/{name}.json"))["type"])
            if kind is None:
                continue
            image = Image.open(io.BytesIO(archive.read(f"{FOLDER}/png/{question['imgname']}"))).convert("RGB")
            chosen.append(Question(f"{part}-{number}", part, kind, image, question["query"], str(question["label"])))
            found += 1
    return chosen


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").rstrip("%").strip())
    except ValueError:
        return None


def is_right(raw: str, label: str) -> bool:
    """ChartQA's usual rule: numbers may be 5% off, words must match. Commas, % and a final full stop are ignored."""
    said, wanted = raw.strip().rstrip("."), label.strip().rstrip(".")
    number, true = _number(said), _number(wanted)
    if number is not None and true is not None:
        return abs(number - true) <= ALLOWED_ERROR * abs(true)
    return said.casefold() == wanted.casefold() != ""
'''
FILES['chhoo/checking.py'] = r'''"""The main check: measure the pixels, then compare with Patram. Any doubt hides the number."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from chhoo.axis import CannotMeasure, Spot, find_category_columns, find_value_axis
from chhoo.bars import measure_bars
from chhoo.colours import series_colours, series_masks, to_lab
from chhoo.lines import measure_points
from chhoo.ocr import ReadText
from chhoo.parsing import WholeReading
from chhoo.placed import numbers_on_graph, place_numbers
from chhoo.printed import read_printed
from chhoo.schema import Value
from chhoo.straighten import straighten
from chhoo.summary import TOLERANCE_FRACTION

UNCLEAR = "The reader could not read this value clearly."
READING_PIXELS = 1.0  # error of finding one edge
NO_TILT = 0.05  # degrees
LEFT_OVER_TILT = math.tan(math.radians(0.2))  # a turned image can still be this much off
NAME_MISSING = "The OCR tool did not find this name under the graph."
DISAGREE = "The measurement and Patram do not agree."
PRINTED = "printed on the graph, not measured"
FOUND = "place not checked"


@dataclass(frozen=True)
class Measured:
    value: float | None
    error: float = 0.0  # possible measuring error, in units of the axis
    reason: str = ""


Key = tuple[str, str]


def measure_graph(image: Image.Image, whole: WholeReading, read_text: ReadText) -> tuple[dict[Key, Measured], float]:
    """(measurement of every value, axis range). Uses Patram's names and axis numbers, never its values."""
    straight, tilt = straighten(image)
    pixels = np.asarray(straight.convert("RGB"))
    texts = read_text(straight)
    axis = find_value_axis(np.asarray(straight.convert("L")), texts, whole.y_axis.ticks)
    columns, spacing, found_names = find_category_columns(texts, whole.categories, axis)
    lab, is_bar = to_lab(pixels), whole.graph_type == "bar"
    colours, legend = series_colours(lab, texts, whole.series, axis, columns, is_bar)
    masks = series_masks(lab, colours, legend, axis)
    spots = (measure_bars(lab, masks, axis, columns, spacing, legend) if is_bar
             else measure_points(masks, columns, spacing))
    left_over = 0.0 if tilt is not None and abs(tilt) < NO_TILT else LEFT_OVER_TILT

    def to_value(spot: Spot, index: int) -> Measured:
        if index not in found_names:
            return Measured(None, reason=NAME_MISSING)
        if spot.row is None:
            return Measured(None, reason=spot.reason)
        pixels_off = axis.error + READING_PIXELS + spot.error + left_over * abs(columns[index] - axis.right)
        return Measured(axis.value(spot.row), pixels_off / abs(axis.slope))

    return {(name, whole.categories[index]): to_value(spot, index)
            for (name, index), spot in spots.items()}, axis.range


def compare(series: str, category: str, patram: float | None, measured: Measured, axis_range: float) -> Value:
    """Accepted only if both agree within 2% of the axis range, even after the possible measuring error."""
    def hidden(reason: str) -> Value:
        return Value(series, category, None, "not_reliable", reason)
    if patram is None:
        return hidden(UNCLEAR)
    if measured.value is None:
        return hidden(measured.reason)
    if abs(patram - measured.value) + measured.error > TOLERANCE_FRACTION * axis_range:
        return hidden(DISAGREE)
    return Value(series, category, patram, "accepted", "")


def _printed_numbers(image: Image.Image, whole: WholeReading, read_text: ReadText) -> dict[Key, float]:
    """If the bars or points are seen, the numbers must fit their heights. Only if they are not seen, place and colour decide."""
    try:
        return read_printed(image, whole, read_text)
    except CannotMeasure:
        return _placed_numbers(image, whole, read_text)
    except Exception:  # one strange graph must not stop a whole book
        logging.exception("Matching the printed numbers failed")
        return {}


def _placed_numbers(image: Image.Image, whole: WholeReading, read_text: ReadText) -> dict[Key, float]:
    try:
        return {key: whole.values[key] for key in place_numbers(image, whole, read_text)}
    except Exception:  # one strange graph must not stop a whole book
        logging.exception("Placing the printed numbers failed")
        return {}


def _found_numbers(image: Image.Image, whole: WholeReading, read_text: ReadText) -> set[Key]:
    try:
        return numbers_on_graph(image, whole, read_text)
    except Exception:  # one strange graph must not stop a whole book
        logging.exception("Looking for the numbers on the graph failed")
        return set()


def add_found(value: Value, patram: float | None, measured: Measured, found: set[Key]) -> Value:
    """Last step: the number is on the graph, but nobody could check its place. Never against a measurement."""
    if value.is_shown or patram is None or measured.value is not None or (value.series, value.category) not in found:
        return value
    return Value(value.series, value.category, patram, "found", FOUND)


def add_printed(value: Value, patram: float | None, measured: Measured, printed: dict[Key, float]) -> Value:
    """Only where nothing could be measured. A measurement that disagrees always wins."""
    if value.is_shown or patram is None or measured.value is not None:
        return value
    if printed.get((value.series, value.category)) != patram:
        return value
    return Value(value.series, value.category, patram, "printed", PRINTED)


def check_graph(image: Image.Image, whole: WholeReading, read_text: ReadText) -> tuple[Value, ...]:
    keys = [(s, c) for s in whole.series for c in whole.categories]
    try:
        measured, axis_range = measure_graph(image, whole, read_text)
    except CannotMeasure as error:
        measured, axis_range = {key: Measured(None, reason=str(error)) for key in keys}, 0.0
    except Exception as error:  # one strange graph must not stop a whole book
        logging.exception("The measurement failed")
        reason = f"The measurement failed ({type(error).__name__})."
        measured, axis_range = {key: Measured(None, reason=reason) for key in keys}, 0.0
    values = tuple(compare(*key, whole.values[key], measured[key], axis_range) for key in keys)
    if all(measured[key].value is not None or whole.values[key] is None for key in keys):
        return values
    printed = _printed_numbers(image, whole, read_text)
    values = tuple(add_printed(value, whole.values[key], measured[key], printed) for key, value in zip(keys, values))
    if all(value.is_shown for value in values):
        return values
    found = _found_numbers(image, whole, read_text)
    return tuple(add_found(value, whole.values[key], measured[key], found) for key, value in zip(keys, values))
'''
FILES['chhoo/colours.py'] = r'''"""Which colour belongs to which series, and where that colour is."""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from chhoo.axis import CannotMeasure, ValueAxis
from chhoo.ocr import Text, plain

Colours = dict[str, list[np.ndarray]]  # a line and its markers can have two colours
SAME_COLOUR = 24.0  # largest colour distance that still counts as the same colour
LIGHTNESS_WEIGHT = 0.5  # bars are often shaded, so lightness counts less than hue
MIN_SWATCH_PIXELS = 12
MARK_WIDTH = 3  # widest legend mark, in text heights
MIN_DIFFERENCE = 15.0  # smallest colour distance between two series
MIN_SECOND_PART = 0.2  # the second colour of a mark must be at least this large, compared with the first
COLOUR_STEP = 8  # size of one colour group when looking for the main colour


def to_lab(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    return lab * np.array([LIGHTNESS_WEIGHT, 1, 1], dtype=np.float32)


def distance(lab: np.ndarray, colour: np.ndarray) -> np.ndarray:
    return np.sqrt(((lab - colour) ** 2).sum(axis=-1))


def _largest_group(pixels: np.ndarray) -> np.ndarray:
    """The middle of the most common colour."""
    steps = np.floor(pixels / COLOUR_STEP).astype(int) + 32  # never negative
    codes = steps[:, 0] * 4096 + steps[:, 1] * 64 + steps[:, 2]
    return np.median(pixels[codes == np.bincount(codes).argmax()], axis=0)


def main_colour(pixels: np.ndarray, *unwanted: np.ndarray) -> tuple[np.ndarray, int] | None:
    """The most common colour that is not one of the unwanted ones, and its pixel count."""
    for colour in unwanted:
        pixels = pixels[distance(pixels, colour) > SAME_COLOUR]
    if len(pixels) < MIN_SWATCH_PIXELS:
        return None
    centre = _largest_group(pixels)
    close = pixels[distance(pixels, centre) <= SAME_COLOUR]
    return np.median(close, axis=0), len(close)


def background_colour(lab: np.ndarray, axis: ValueAxis) -> np.ndarray:
    return _largest_group(lab[max(0, round(axis.top)):round(axis.bottom), round(axis.right):].reshape(-1, 3))


def _legend_colour(lab: np.ndarray, spot: Text, texts: list[Text], background: np.ndarray) -> list[np.ndarray]:
    """The one or two colours of the mark just left of a name in the legend. Text ink is not a mark."""
    top, bottom = round(spot.top), round(spot.bottom)
    before = [t.right for t in texts if t.right < spot.x and abs(t.y - spot.y) < spot.height / 2]
    left = round(max([0, spot.left - MARK_WIDTH * spot.height, *before]))  # never the mark of the name before
    right = round(spot.left + 0.8 * spot.height)  # the OCR tool sometimes includes the mark in the text
    patch = lab[top:bottom, left:right].reshape(-1, 3)
    if not len(patch):
        return []
    around = np.median(lab[max(0, top - 2):bottom + 2, left:round(spot.right)].reshape(-1, 3), axis=0)
    unwanted = (background, around, np.zeros(3, dtype=np.float32))
    first = main_colour(patch, *unwanted)
    if first is None:
        return []
    mixed = [first[0] + (other - first[0]) * part for other in (background, around) for part in (0.25, 0.5, 0.75)]
    second = main_colour(patch, *unwanted, first[0], *mixed)  # soft edges are a mix, not a second colour
    return [first[0], second[0]] if second and second[1] >= MIN_SECOND_PART * first[1] else [first[0]]


def _only_colour(lab: np.ndarray, axis: ValueAxis, columns: list[float], background: np.ndarray, is_bar: bool) -> np.ndarray:
    """One series without a legend: the main colour at the foot of the bars, or in the whole plot."""
    if is_bar:
        rows = slice(round(axis.bottom) - 9, round(axis.bottom) - 4)
        area = np.concatenate([lab[rows, round(x) - 3:round(x) + 4].reshape(-1, 3) for x in columns])
    else:
        plot = lab[max(0, round(axis.top)):round(axis.bottom), round(axis.right):].reshape(-1, 3)
        area = plot[np.hypot(plot[:, 1], plot[:, 2]) > SAME_COLOUR]
    found = main_colour(area, background)
    if found is None:
        raise CannotMeasure("The colour of the bars or line was not found.")
    return found[0]


def series_colours(lab: np.ndarray, texts: list[Text], series: tuple[str, ...], axis: ValueAxis,
                   columns: list[float], is_bar: bool) -> tuple[Colours, list[Text]]:
    """(colours of every series, places of the legend names)."""
    background = background_colour(lab, axis)
    if len(series) == 1:
        return {series[0]: [_only_colour(lab, axis, columns, background, is_bar)]}, []
    colours, legend = {}, []
    for name in series:
        spots = [text for text in texts if plain(text.text) == plain(name)]
        marks = [(spot, found) for spot in spots if (found := _legend_colour(lab, spot, texts, background))]
        if len(marks) != 1:
            raise CannotMeasure(f"The colour of {name} was not found in the legend.")
        colours[name] = marks[0][1][:1] if is_bar else marks[0][1]
        legend.append(marks[0][0])
    if any(distance(a, b) <= MIN_DIFFERENCE for one, two in combinations(colours.values(), 2) for a in one for b in two):
        raise CannotMeasure("Two series have almost the same colour.")
    return colours, legend


def series_masks(lab: np.ndarray, colours: Colours, legend: list[Text], axis: ValueAxis) -> dict[str, np.ndarray]:
    """For every series, the plot pixels that are closest to its colours. The legend itself is left out."""
    by_series = [np.min([distance(lab, c) for c in own], axis=0) for own in colours.values()]
    all_distances = np.stack([*by_series, distance(lab, background_colour(lab, axis))])
    nearest = all_distances.argmin(axis=0)
    inside = np.zeros(lab.shape[:2], bool)
    inside[max(0, round(axis.top) - 12):round(axis.bottom) + 12, round(axis.right):] = True
    for spot in legend:
        inside[round(spot.top) - 3:round(spot.bottom) + 4, max(0, round(spot.left - MARK_WIDTH * spot.height)):round(spot.right) + 3] = False
    return {name: (nearest == i) & (all_distances[i] <= SAME_COLOUR) & inside for i, name in enumerate(colours)}
'''
FILES['chhoo/finder.py'] = r'''"""Find graphs on a page: Docling Heron finds pictures, Patram says bar, line or other.

Heron only gives areas. It never reads a graph.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

from chhoo.readers import Box

HERON_ID = "docling-project/docling-layout-heron"
HERON_REVISION = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
MIN_SCORE = 0.3  # Heron's own example uses 0.6. We go lower to miss less, because Patram sorts them after
MARGIN = 0.02  # part of the page added on each side, so axis numbers are not cut off
TOP_MARGIN = 0.04  # more at the top: on our tuning pages some titles sat just above the box
MIN_SIDE = 0.05  # smaller than this part of the page is a logo or a speck
MOSTLY_INSIDE = 0.8
STRONG_SCORE = 0.6  # only pictures this sure can split a larger box into separate graphs
KIND_TOKENS = 16
KIND_PROMPT = "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other."


@dataclass(frozen=True)
class Picture:
    box: Box
    score: float


FindPictures = Callable[[Image.Image], list[Picture]]


def parse_kind(raw: str) -> str:
    """'bar', 'line' or 'other' only when the answer is clear, else 'unclear'."""
    words = re.findall(r"[a-z']+", raw.lower())
    kinds = {word.removesuffix("s") for word in words if word.removesuffix("s") in ("bar", "line", "other")}
    return kinds.pop() if len(kinds) == 1 and not {"not", "no"} & set(words) else "unclear"


def add_margin(box: Box, size: tuple[int, int]) -> Box:
    (left, top, right, bottom), (width, height) = box, size
    dx, up, down = round(MARGIN * width), round(TOP_MARGIN * height), round(MARGIN * height)
    return max(0, left - dx), max(0, top - up), min(width, right + dx), min(height, bottom + down)


def _area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _inside(small: Box, big: Box) -> bool:
    shared = (max(small[0], big[0]), max(small[1], big[1]), min(small[2], big[2]), min(small[3], big[3]))
    return _area(shared) >= MOSTLY_INSIDE * _area(small)


def _without_repeats(boxes: list[Box], scores: dict[Box, float]) -> list[Box]:
    """Largest first. A box around two or more strong pictures is dropped, else the largest box wins."""
    if not boxes:
        return []
    big, rest = boxes[0], boxes[1:]
    inner = _without_repeats([box for box in rest if _inside(box, big) and scores[box] >= STRONG_SCORE], scores)
    outer = _without_repeats([box for box in rest if not _inside(box, big)], scores)
    return (inner if len(inner) > 1 else [big]) + outer


def tidy(pictures: list[Picture], size: tuple[int, int]) -> list[Picture]:
    """Drop specks and repeats, add a margin, and sort from top to bottom."""
    width, height = size
    scores = {p.box: p.score for p in pictures
              if p.box[2] - p.box[0] >= MIN_SIDE * width and p.box[3] - p.box[1] >= MIN_SIDE * height}
    kept = _without_repeats(sorted(scores, key=_area, reverse=True), scores)
    return [Picture(add_margin(box, size), scores[box]) for box in sorted(kept, key=lambda b: (b[1], b[0]))]


def load_heron(device: str = "cpu") -> FindPictures:  # pragma: no cover - needs the model weights
    """Load the layout model. Returns a function: page image -> tidy pictures."""
    import torch
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

    processor = RTDetrImageProcessor.from_pretrained(HERON_ID, revision=HERON_REVISION)
    model = RTDetrV2ForObjectDetection.from_pretrained(HERON_ID, revision=HERON_REVISION).to(device).eval()

    def find(page: Image.Image) -> list[Picture]:
        inputs = processor(images=[page], return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**inputs)
        found = processor.post_process_object_detection(
            output, target_sizes=torch.tensor([page.size[::-1]]), threshold=MIN_SCORE)[0]
        items = zip(found["boxes"].tolist(), found["scores"].tolist(), found["labels"].tolist())
        return tidy([Picture(tuple(round(v) for v in box), round(score, 3)) for box, score, label in items
                     if model.config.id2label[label].lower() == "picture"], page.size)

    return find
'''
FILES['chhoo/gpu_run.py'] = r'''"""Everything that needs the GPU, in one run that can be stopped and started again.

kaggle/final_run_cell.py is made from this file. Every answer is saved at once, and saved work is never repeated.
"""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
import time
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chhoo import benchmark, finder
from chhoo.finder import HERON_REVISION, KIND_PROMPT, Picture
from chhoo.ocr import ReadText
from chhoo.patram_reader import DIRECT_TOKENS, JSON_PROMPT, JSON_TOKENS, REVISION, AskModel, PatramReader, direct_prompt, plain_prompt
from chhoo.pipeline import fingerprint, load_readings, read_graph, render_pages, save_all, to_line
from chhoo.readers import GRAPH_KINDS
from chhoo.straighten import straighten
from chhoo.synthetic import SPECS, draw_graph

HOURS = 8.0  # stop cleanly before Kaggle closes the session
FINDER_SETTINGS = (finder.MIN_SCORE, finder.STRONG_SCORE, finder.MIN_SIDE, finder.MOSTLY_INSIDE, finder.MARGIN, finder.TOP_MARGIN)
DAMAGE = {"clean": 15, "blur": 17, "tilt": 16, "all damage": 18}  # name -> number of the synthetic graph
COVERED = ("Girls", "2001")
FOUR_BIT_GRAPHS = 10
STRAIGHTEN = True  # Kaggle, 27 Dec 2026: a 2 degree tilt gave errors of 1 to 5, straightened 0 to 0.5 (one graph)
FILES = ("damage.jsonl", "pictures.jsonl", "readings.areas.jsonl", "readings.jsonl", "synthetic_full.jsonl",
         "synthetic_4bit.jsonl", "benchmark.jsonl", "loads.jsonl", "settings.jsonl", "graph_areas.jsonl")
Say = Callable[..., None]


class Stopped(Exception):
    """The time is over. Everything is saved."""


@dataclass(frozen=True)
class Models:
    """The heavy parts, so the run can be tested without a GPU."""
    load_patram: Callable[..., tuple[AskModel, dict]]
    load_heron: Callable[[str], Callable[[Image.Image], list[Picture]]]
    free_memory: Callable[[], None]
    peak_memory: Callable[[], list[float]]
    questions: Callable[[], list[benchmark.Question]]


class Store:
    """One results file. Rows are added at once, and a cut-off last line is dropped."""

    def __init__(self, path: Path) -> None:
        self._path, self.rows = path, load_readings(path)
        save_all(path, self.rows)

    def has(self, **wanted: object) -> bool:
        return any(all(row.get(name) == value for name, value in wanted.items()) for row in self.rows)

    def add(self, row: dict) -> None:
        with self._path.open("a", encoding="utf-8") as file:
            file.write(to_line(row))
        self.rows = [*self.rows, row]


class Clock:
    def __init__(self, hours: float) -> None:
        self._end = time.monotonic() + hours * 3600

    def check(self) -> None:
        if time.monotonic() >= self._end:
            raise Stopped("The time is over. Everything is saved. Run the cell again to go on.")


def _settings() -> str:
    parts = (REVISION, HERON_REVISION, KIND_PROMPT, JSON_PROMPT, JSON_TOKENS, FINDER_SETTINGS, benchmark.REVISION, benchmark.SEED)
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def page_list(plan: dict) -> list[tuple[str, int, str]]:
    """(document, page number, group). Test pages first."""
    parts = (("test_with_graphs", "test"), ("test_without_graphs", "test"), ("tuning", "tuning"))
    return [(doc, number, group) for part, group in parts for doc, numbers in plan[part].items() for number in numbers]


def _pages(todo: list[tuple[str, int, str]], pdfs: dict[str, Path]) -> Iterator[tuple[str, int, str, Image.Image]]:
    for doc, number, group in todo:
        yield doc, number, group, next(render_pages(pdfs[doc], {number}))[1]


def _page_id(doc: str, number: int) -> str:
    return f"{doc}-p{number:03d}"


def _use_older_areas(folder: Path, areas: Store, plan: dict) -> None:
    """The older cell find_graphs_cell.py saved the same facts in another file."""
    groups = {_page_id(doc, number): (doc, number, group) for doc, number, group in page_list(plan)}
    for row in load_readings(folder / "graph_areas.jsonl"):
        same = (row.get("patram"), row.get("heron"), row.get("prompt"), tuple(row.get("settings", ()))) == (
            REVISION, HERON_REVISION, KIND_PROMPT, FINDER_SETTINGS)
        if same and row["page"] in groups and not areas.has(page=row["page"]):
            areas.add(_area_row(plan, *groups[row["page"]], row["size"], row["areas"], row["heron_seconds"]))


def _area_row(plan: dict, doc: str, number: int, group: str, size: list[int], areas: list[dict], seconds: float) -> dict:
    document = plan["documents"][doc]
    return {"reader": PatramReader.name, "pdf_sha256": document["sha256"], "source_link": document["url"], "part_of_pdf": True,
            "page": _page_id(doc, number), "group": group, "size": list(size), "areas": areas, "heron_seconds": seconds}


def find_pictures(todo: list, pdfs: dict[str, Path], pictures: Store, areas: Store, models: Models, clock: Clock, say: Say) -> None:
    left = [item for item in todo if not (pictures.has(page=_page_id(*item[:2])) or areas.has(page=_page_id(*item[:2])))]
    if not left:
        return
    say(f"Heron looks for pictures on {len(left)} pages")
    find = models.load_heron("cuda:0")
    for doc, number, _, page in _pages(left, pdfs):
        clock.check()
        start = time.perf_counter()
        found = find(page)
        pictures.add({"page": _page_id(doc, number), "size": list(page.size), "heron_seconds": round(time.perf_counter() - start, 3),
                      "pictures": [[list(p.box), p.score] for p in found]})
    del find
    models.free_memory()


class Run:
    """The questions to Patram. The model is loaded only if a question is left."""

    def __init__(self, folder: Path, token: str, models: Models, clock: Clock, say: Say, read_text: ReadText) -> None:
        self._token, self._models, self._clock, self._say, self._read_text = token, models, clock, say, read_text
        self._ask, self._details, self._precision = None, {}, ""
        self.store = {name: Store(folder / name) for name in FILES if name not in ("settings.jsonl", "graph_areas.jsonl")}

    def _patram(self, precision: str = "full") -> AskModel:
        if self._precision != precision:
            self.unload()
            self._say(f"Loading Patram ({precision})")
            start = time.perf_counter()
            self._ask, self._details = self._load(precision)
            self._precision = precision
            self.store["loads.jsonl"].add({"precision": precision, "load_seconds": round(time.perf_counter() - start, 1), **self._details})
        return self._ask

    def _load(self, precision: str) -> tuple[AskModel, dict]:
        if precision == "4-bit":
            return self._models.load_patram(self._token, four_bit=True)
        try:
            return self._models.load_patram(self._token)
        except Exception as error:  # without the model nothing else can run
            raise SystemExit(f"Patram could not be loaded: {self.clean(error)}") from None

    def unload(self) -> None:
        if self._ask is not None:
            self.store["loads.jsonl"].add({"precision": self._precision, "peak_gib": self._models.peak_memory(), **self._details})
        self._ask, self._precision = None, ""
        self._models.free_memory()

    def _timed(self, image: Image.Image, prompt: str, limit: int, precision: str = "full") -> dict:
        self._clock.check()
        ask = self._patram(precision)
        start = time.perf_counter()
        raw = ask(image, prompt, limit)
        return {"raw": raw, "seconds": round(time.perf_counter() - start, 2)}

    def _safe(self, name: str, work: Callable[[], None]) -> None:
        """One question that breaks must not stop the others."""
        try:
            work()
        except Stopped:
            raise
        except Exception as error:
            self._say(f"{name} did not work and will be tried again in the next run: {self.clean(error)}")
            self._models.free_memory()

    def clean(self, error: Exception) -> str:
        return f"{type(error).__name__}: {error}".replace(self._token, "[hidden]")[:200]

    def damage(self) -> None:
        images = {name: draw_graph(SPECS[number - 1]) for name, number in DAMAGE.items()}
        images |= {f"{name}, straightened": straighten(images[name])[0] for name in ("tilt", "all damage")}
        direct = plain_prompt(*COVERED)
        questions = [(name, "json", JSON_PROMPT, JSON_TOKENS) for name in images]
        questions += [(name, "direct", direct, DIRECT_TOKENS) for name in ("all damage", "all damage, straightened")]
        questions += [(name, "abstain", direct_prompt(*COVERED), DIRECT_TOKENS) for name in ("clean", "all damage", "all damage, straightened")]
        store = self.store["damage.jsonl"]
        for name, question, prompt, limit in questions:
            if not store.has(image=name, question=question):
                self._safe(f"Damage test {name}", lambda: store.add(
                    {"image": name, "question": question, **self._timed(images[name], prompt, limit)}))

    def kinds(self, todo: list, pdfs: dict[str, Path], plan: dict) -> None:
        areas = self.store["readings.areas.jsonl"]
        found = {row["page"]: row for row in self.store["pictures.jsonl"].rows}
        left = [item for item in todo if not areas.has(page=_page_id(*item[:2]))]
        for doc, number, group, page in _pages(left, pdfs):
            saved = found[_page_id(doc, number)]
            pictures = [Picture(tuple(box), score) for box, score in saved["pictures"]]

            def ask_about_page() -> None:
                self._clock.check()
                reader = PatramReader(self._patram() if pictures else None, lambda _: pictures, {})
                kinds = reader.find_areas(page, saved["page"])
                areas.add(_area_row(plan, doc, number, group, saved["size"], kinds, saved["heron_seconds"]))
                self._say(f"{saved['page']}: {[a['kind'] for a in kinds]}")
            self._safe(saved["page"], ask_about_page)

    def graphs(self, todo: list, pdfs: dict[str, Path], plan: dict) -> None:
        store, areas = self.store["readings.jsonl"], {row["page"]: row for row in self.store["readings.areas.jsonl"].rows}
        for doc, number, group in todo:
            boxes = [tuple(a["box"]) for a in areas.get(_page_id(doc, number), {"areas": []})["areas"] if a["kind"] in GRAPH_KINDS]
            left = [(f"{_page_id(doc, number)}-g{i}", box) for i, box in enumerate(boxes, 1)]
            left = [(graph_id, box) for graph_id, box in left if not store.has(graph_id=graph_id)]
            if not left:
                continue
            page = next(render_pages(pdfs[doc], {number}))[1]
            document = plan["documents"][doc]
            for graph_id, box in left:
                def read() -> None:
                    self._clock.check()
                    reader = PatramReader(self._patram(), lambda _: [], self._details)
                    row = read_graph(reader, page, box, graph_id, STRAIGHTEN, self._read_text)
                    store.add({**row, "source_link": document["url"], "page": number, "pdf_sha256": document["sha256"], "group": group})
                    self._say(f"read: {graph_id}, {row['seconds']:.0f} s")
                self._safe(graph_id, read)

    def synthetic(self, precision: str, name: str, total: int) -> None:
        store = self.store[name]
        for number, spec in enumerate(SPECS[:total], start=1):
            graph_id = f"synthetic-p{number:03d}-g1"
            if not store.has(graph_id=graph_id):
                store.add({"graph_id": graph_id, "precision": precision,
                           **self._timed(draw_graph(spec), JSON_PROMPT, JSON_TOKENS, precision)})

    def benchmark(self) -> None:
        store = self.store["benchmark.jsonl"]
        if len(store.rows) >= benchmark.QUESTIONS or store.has(last=True):
            return
        questions = self._models.questions()
        for number, question in enumerate(questions, start=1):
            if not store.has(id=question.id):
                answer = self._timed(question.image, question.text + benchmark.ENDING, DIRECT_TOKENS)
                store.add({"id": question.id, "part": question.part, "kind": question.kind, "seconds": answer["seconds"],
                           "right": benchmark.is_right(answer["raw"], question.label), "last": number == len(questions)})

    def four_bit(self) -> None:
        try:
            self.synthetic("4-bit", "synthetic_4bit.jsonl", FOUR_BIT_GRAPHS)
        except Stopped:
            raise
        except Exception as error:
            self._ask, self._precision = None, ""
            self.store["loads.jsonl"].add({"precision": "4-bit", "error": self.clean(error)})
            self._say(f"The 4-bit test did not work: {self.clean(error)}")


def run(folder: Path, plan: dict, pdfs: dict[str, Path], token: str, models: Models, read_text: ReadText,
        say: Say = print, hours: float = HOURS) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    settings = Store(folder / "settings.jsonl")
    if settings.rows and not settings.has(settings=_settings()):
        raise SystemExit(f"{folder} was made with other settings. Rename it, then run again.")
    if not settings.rows:
        settings.add({"settings": _settings()})
    clock, todo = Clock(hours), page_list(plan)
    work = Run(folder, token, models, clock, say, read_text)
    _use_older_areas(folder, work.store["readings.areas.jsonl"], plan)
    find_pictures(todo, pdfs, work.store["pictures.jsonl"], work.store["readings.areas.jsonl"], models, clock, say)
    steps = (("1 of 6: bar, line or other", lambda: work.kinds(todo, pdfs, plan)),
             ("2 of 6: reading the graphs", lambda: work.graphs(todo, pdfs, plan)),
             ("3 of 6: public benchmark (ChartQA, GPL-3.0, not copied)", lambda: work._safe("The benchmark", work.benchmark)),
             ("4 of 6: damage tests", work.damage),
             ("5 of 6: synthetic graphs, full weights",
              lambda: work._safe("The synthetic test", lambda: work.synthetic("full", "synthetic_full.jsonl", len(SPECS)))),
             ("6 of 6: synthetic graphs, 4-bit", work.four_bit))
    for name, step in steps:
        say(f"\nStep {name}")
        step()
    work.unload()


def copy_older_results(inputs: Path, folder: Path) -> list[str]:
    """Results of an earlier session, added with Add Input. The newest longest file wins; nothing is overwritten."""
    copied = []
    for name in FILES:
        found = sorted(inputs.rglob(name), key=lambda path: path.stat().st_size)
        if found and not (folder / name).exists():
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy(found[-1], folder / name)
            copied.append(name)
    return copied


def get_pdf(name: str, document: dict, temporary: Path, inputs: Path) -> Path:
    """The exact PDF: already here, or uploaded by hand, or from the publisher."""
    path = temporary / f"{name}.pdf"
    for candidate in [path, *inputs.rglob("*.pdf")]:
        if candidate.exists() and fingerprint(candidate) == document["sha256"]:
            return candidate
    advice = "Add the PDF with Add Input > Upload, then run again."
    try:
        with urllib.request.urlopen(document["url"], timeout=300) as reply:
            content = reply.read()
    except OSError as error:
        raise SystemExit(f"Could not download {name} ({type(error).__name__}). {advice}") from None
    if hashlib.sha256(content).hexdigest() != document["sha256"]:
        raise SystemExit(f"{name}: the site sent a different file. {advice}")
    temporary.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def real_models() -> Models:  # pragma: no cover - needs a GPU
    import torch

    from chhoo.patram_reader import load_patram

    def free_memory() -> None:
        gc.collect()
        torch.cuda.empty_cache()

    def load(token: str, four_bit: bool = False) -> tuple[AskModel, dict]:
        torch.cuda.init()  # the counters below fail with "Invalid device argument" before this
        free_memory()
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
        return load_patram(token, four_bit)

    def peak_memory() -> list[float]:
        return [round(torch.cuda.max_memory_allocated(i) / 1024**3, 2) for i in range(torch.cuda.device_count())]

    return Models(load, finder.load_heron, free_memory, peak_memory, lambda: benchmark.choose(benchmark.open_archive()))
'''
FILES['chhoo/lines.py'] = r'''"""Measure points on a line graph. A point must look like the other points of its line."""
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
'''
FILES['chhoo/ocr.py'] = r'''"""Open-source OCR (RapidOCR, Apache 2.0). It only checks axis numbers and finds printed names. It never supplies a value."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from chhoo.parsing import parse_number

THREADS = 2  # leaves room for other work on a small computer
ENLARGE = 2  # the OCR tool misses small lone numbers and names at normal size


@dataclass(frozen=True)
class Text:
    """Printed text and where it is, in pixels."""
    text: str
    left: float
    top: float
    right: float
    bottom: float

    @property
    def x(self) -> float:
        return (self.left + self.right) / 2

    @property
    def y(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height(self) -> float:
        return self.bottom - self.top


ReadText = Callable[[Image.Image], list[Text]]


def load_ocr() -> ReadText:
    """The model files come inside the package, so nothing is downloaded."""
    from rapidocr import RapidOCR

    engine = RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": THREADS})

    def read_text(image: Image.Image) -> list[Text]:
        found = engine(np.asarray(image.convert("RGB"))[:, :, ::-1], use_cls=False)
        if found.txts is None:
            return []
        return [Text(text, *box.min(axis=0).tolist(), *box.max(axis=0).tolist())
                for text, box in zip(found.txts, found.boxes)]

    return read_text


def plain(name: str) -> str:
    """Letters and digits only, so '20-24' and '20.24' count as the same name."""
    return "".join(letter for letter in name.casefold() if letter.isalnum())


def words(text: Text) -> list[Text]:
    """Split one long text at its spaces. Places are estimated from the letter count."""
    size = (text.right - text.left) / max(1, len(text.text))
    parts, start = [], 0
    for part in text.text.split(" "):
        if part:
            left = text.left + start * size
            parts.append(Text(part, left, text.top, left + len(part) * size, text.bottom))
        start += len(part) + 1
    return parts


def find_name(texts: list[Text], name: str) -> list[Text]:
    """Every place where the name is printed on its own, or as one word of a longer text."""
    whole = [text for text in texts if plain(text.text) == plain(name)]
    return whole or [word for text in texts for word in words(text) if plain(word.text) == plain(name)]


def _overlap(a: Text, b: Text) -> bool:
    return min(a.right, b.right) > max(a.left, b.left) and abs(a.y - b.y) < min(a.height, b.height) / 2


def read_twice(image: Image.Image, read_text: ReadText) -> list[Text]:
    """Texts at normal size, plus the ones found only at double size. Two different numbers at one place: use neither."""
    normal = read_text(image)
    large = image.resize((ENLARGE * image.width, ENLARGE * image.height), Image.Resampling.LANCZOS)
    second = [replace(t, left=t.left / ENLARGE, top=t.top / ENLARGE, right=t.right / ENLARGE, bottom=t.bottom / ENLARGE)
              for t in read_text(large)]

    def differs(text: Text) -> bool:
        return parse_number(text.text) is not None and any(
            _overlap(text, other) and plain(text.text) != plain(other.text) for other in second)
    return [replace(t, text="?") if differs(t) else t for t in normal] + [
        t for t in second if not any(_overlap(t, other) for other in normal)]
'''
FILES['chhoo/parsing.py'] = r'''"""Turn a reader's raw text into data. When in doubt, refuse: never guess."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from chhoo.schema import GRAPH_TYPES, Axis

# Plain digits, or commas in Western (1,200) or Indian (1,20,000) style.
_NUMBER = re.compile(r"([+-]?(?:\d{1,3}(?:,\d{2,3})*,\d{3}|\d+)(?:\.\d+)?)\s*(.*)")


class ReadingError(ValueError):
    """The reader's answer cannot be used."""


@dataclass(frozen=True)
class WholeReading:
    graph_type: str
    title: str
    x_axis: Axis
    y_axis: Axis
    series: tuple[str, ...]
    categories: tuple[str, ...]
    values: dict[tuple[str, str], float | None]


def _finite(raw: str | int | float) -> float | None:
    try:
        number = float(raw)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def parse_number(raw: object, unit: str = "") -> float | None:
    """Return a number only if the answer is one clear number, else None."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return _finite(raw)
    if not isinstance(raw, str):
        return None
    text = raw.strip().rstrip(".").replace("\u2212", "-")
    match = _NUMBER.fullmatch(text)
    if not match:
        return None
    number, trailing = match.groups()
    allowed = unit.strip().lower() or "%"
    if trailing and trailing.lower() != allowed:
        return None
    return _finite(number.replace(",", ""))


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _axis(data: object) -> Axis:
    if not isinstance(data, dict):
        return Axis()
    ticks = data.get("ticks")
    numbers = [parse_number(t) for t in ticks] if isinstance(ticks, list) else []
    return Axis(_text(data.get("label")), _text(data.get("unit")),
                tuple(n for n in numbers if n is not None))


def _names(data: dict, key: str) -> tuple[str, ...]:
    raw = data.get(key)
    if not isinstance(raw, list) or not raw:
        raise ReadingError(f"The answer has no list of {key}")
    names = tuple(_text(name) for name in raw)
    if "" in names or len(set(names)) != len(names):
        raise ReadingError(f"The answer has empty or repeated {key}")
    return names


def _no_repeated_keys(pairs: list[tuple[str, object]]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ReadingError("The answer gives the same item twice")
    return data


def _load_json(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ReadingError("The answer is not text")
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end < start:
        raise ReadingError("The answer is not JSON")
    try:
        data = json.loads(raw[start:end + 1], object_pairs_hook=_no_repeated_keys)
        json.dumps(data, ensure_ascii=False).encode("utf-8")  # fails on broken characters
        return data
    except ReadingError:
        raise
    except (ValueError, RecursionError) as error:
        raise ReadingError("The answer is broken JSON") from error


def parse_whole(raw: str) -> WholeReading:
    data = _load_json(raw)
    if data.get("graph_type") not in GRAPH_TYPES:
        raise ReadingError("The graph is not a bar or line graph")
    series, categories = _names(data, "series"), _names(data, "categories")
    y_axis = _axis(data.get("y_axis"))
    table = data.get("values")
    if not isinstance(table, dict) or set(table) != set(series):
        raise ReadingError("The values do not match the series")
    values: dict[tuple[str, str], float | None] = {}
    for name in series:
        row = table[name]
        if not isinstance(row, list) or len(row) != len(categories):
            raise ReadingError("The number of values does not match the categories")
        values.update({(name, c): parse_number(v, y_axis.unit) for c, v in zip(categories, row)})
    return WholeReading(data["graph_type"], _text(data.get("title")), _axis(data.get("x_axis")),
                        y_axis, series, categories, values)
'''
FILES['chhoo/patram_reader.py'] = r'''"""The real reader: Patram 1.5 on our own GPU. Heavy imports happen only in load_patram."""
from __future__ import annotations

import time
from collections.abc import Callable

from PIL import Image

from chhoo.finder import KIND_PROMPT, KIND_TOKENS, FindPictures, parse_kind
from chhoo.readers import Box, Reader

MODEL_ID = "bharatgenai/Patram1.5-7B"
REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"  # fixed, so results can be repeated
JSON_TOKENS, DIRECT_TOKENS = 1024, 64  # real graphs can have 30 values; a cut-off answer cannot be used

JSON_PROMPT = """Read this bar or line graph. Return only JSON, no other text, in this form:
{"graph_type": "bar or line", "title": "...", "x_axis": {"label": "...", "unit": "..."},
"y_axis": {"label": "...", "unit": "...", "ticks": [every number printed on the value axis]},
"series": ["name", ...], "categories": ["name", ...], "values": {"series name": [number, ...]}}
Give one value per category, in the same order. A value can lie between two axis numbers.
If a value is covered or cannot be read clearly, write "unclear" in place of the number."""

# The model card gives no abstain prompt. It says the model answers "I don't know" when text
# cannot be read as asked, so we use those words.
ABSTAIN_ENDING = """If this cannot be read from the page as asked, say "I don't know"."""

AskModel = Callable[[Image.Image, str, int], str]


def plain_prompt(series: str, category: str) -> str:
    """Only for the damage test. Without the ending below, Patram invented numbers for a hidden bar."""
    return f"In this graph, what is the value of {series} for {category}? Answer with the number only."


def direct_prompt(series: str, category: str) -> str:
    return f"In this graph, what is the value of {series} for {category}? {ABSTAIN_ENDING}"


class PatramReader(Reader):
    """Reads graphs with Patram. Hand-marked boxes, if given for a page, replace the automatic search."""

    name = "patram-1.5-7b"
    is_mock = False

    def __init__(self, ask: AskModel, find_pictures: FindPictures, run_details: dict,
                 marked_by_hand: dict[str, list[Box]] | None = None) -> None:
        self._ask, self._find_pictures, self._run_details = ask, find_pictures, run_details
        self._marked_by_hand = marked_by_hand or {}

    def marked_areas(self, page_id: str) -> list[dict] | None:
        boxes = self._marked_by_hand.get(page_id)
        return None if boxes is None else [{"box": list(box), "kind": "marked by hand"} for box in boxes]

    def find_areas(self, page: Image.Image, page_id: str) -> list[dict]:
        areas = []
        for picture in self._find_pictures(page):
            start = time.perf_counter()
            raw = self._ask(page.crop(picture.box), KIND_PROMPT, KIND_TOKENS)
            areas.append({"box": list(picture.box), "score": picture.score, "kind": parse_kind(raw), "raw": raw,
                          "seconds": round(time.perf_counter() - start, 1)})
        return areas

    def read_whole(self, image: Image.Image, graph_id: str) -> str:
        return self._ask(image, JSON_PROMPT, JSON_TOKENS)

    def read_value(self, image: Image.Image, graph_id: str, series: str, category: str) -> str:
        return self._ask(image, direct_prompt(series, category), DIRECT_TOKENS)

    def details(self) -> dict:
        return self._run_details


def load_patram(token: str, four_bit: bool = False) -> tuple[AskModel, dict]:  # pragma: no cover - needs a GPU
    """Load the full model across all GPUs, or a 4-bit one on one GPU. Returns (ask function, facts about this run)."""
    import torch
    from transformers import AutoModelForImageTextToText
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    options = {"revision": REVISION, "token": token}
    processor_class = get_class_from_dynamic_module(
        "processing_patram15.Patram15Processor", MODEL_ID, **options)
    processor = processor_class.from_pretrained(MODEL_ID, trust_remote_code=True, **options)
    if four_bit:
        from transformers import BitsAndBytesConfig
        placing = {"device_map": {"": 0}, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["vision_tower", "adapter", "lm_head"])}  # the picture part fails in 4-bit, so only the language part is
    else:
        placing = {"device_map": "auto"}
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16, **placing, **options).eval()

    def ask(image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return ask, {"gpu": " + ".join(gpus), "model_revision": REVISION}
'''
FILES['chhoo/pipeline.py'] = r'''"""PDF -> readings.jsonl (raw answers) -> graph records."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Collection, Iterator
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from chhoo.checking import DISAGREE, check_graph
from chhoo.ocr import ReadText
from chhoo.parsing import ReadingError, WholeReading, parse_whole
from chhoo.readers import GRAPH_KINDS, Box, Reader
from chhoo.schema import Axis, GraphRecord, Value
from chhoo.straighten import straighten

PAGE_DPI = 150
PDF_POINTS_PER_INCH = 72
NOT_CHECKED = "Not checked yet."
MAX_DIRECT = 4  # direct questions for one graph, because each one takes many seconds


def render_pages(pdf_path: Path, wanted: Collection[int] | None = None) -> Iterator[tuple[int, Image.Image]]:
    """Yield (page number starting at 1, page image). wanted: only these pages."""
    with pdfium.PdfDocument(pdf_path) as pdf:
        for index in range(len(pdf)):
            if wanted is not None and index + 1 not in wanted:
                continue
            image = pdf[index].render(scale=PAGE_DPI / PDF_POINTS_PER_INCH).to_pil()
            yield index + 1, image.convert("RGB")


def load_readings(path: Path) -> list[dict]:
    """Load saved readings. A cut-off last line (stopped run) is ignored."""
    if not path.exists():
        return []
    lines = path.read_bytes().removesuffix(b"\n").split(b"\n") if path.stat().st_size else []
    rows = []
    for number, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line.decode("utf-8")))
        except ValueError as error:
            if number == len(lines):
                break
            raise ValueError(f"{path} is damaged at line {number}") from error
    return rows


def to_line(row: dict) -> str:
    return json.dumps(row, ensure_ascii=True) + "\n"


def save_all(path: Path, rows: list[dict]) -> None:
    """Replace the file in one step, so a crash cannot lose saved readings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(to_line(row) for row in rows), encoding="utf-8")
    temporary.replace(path)


def fingerprint(pdf_path: Path) -> str:
    with open(pdf_path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _doubtful(whole: WholeReading, checked: tuple[Value, ...]) -> list[tuple[str, str]]:
    """Values worth a direct question: unclear, or the measurement does not agree.
    The answer is saved, but only the measurement can accept a number."""
    disagree = [(value.series, value.category) for value in checked if value.reason == DISAGREE]
    unclear = [key for key, number in whole.values.items() if number is None]
    return [*unclear, *disagree][:MAX_DIRECT if checked else None]


def _ask_direct(reader: Reader, crop: Image.Image, original: Image.Image, graph_id: str, whole_raw: str,
                read_text: ReadText | None) -> list[dict]:
    try:
        whole = parse_whole(whole_raw)
    except ReadingError:
        return []  # build_records reports the reason from the saved raw answer
    checked = check_graph(original, whole, read_text) if read_text else ()
    answers = []
    for series, category in _doubtful(whole, checked):
        start = time.perf_counter()
        raw = reader.read_value(crop, graph_id, series, category)
        answers.append({"series": series, "category": category, "raw": raw, "seconds": round(time.perf_counter() - start, 3)})
    return answers


def read_graph(reader: Reader, page: Image.Image, box: Box, graph_id: str, straighten_first: bool,
               read_text: ReadText | None = None) -> dict:
    """read_text: also measure now, and ask again about values the measurement does not support."""
    start = time.perf_counter()
    crop = straighten(page.crop(box))[0] if straighten_first else page.crop(box)
    whole_raw = reader.read_whole(crop, graph_id)
    whole_seconds = round(time.perf_counter() - start, 3)
    direct = _ask_direct(reader, crop, page.crop(box), graph_id, whole_raw, read_text)
    return {
        **reader.details(), "graph_id": graph_id, "box": list(box), "straightened": straighten_first,
        "reader": reader.name, "is_mock": reader.is_mock,
        "whole_raw": whole_raw, "direct": direct, "whole_seconds": whole_seconds,
        "seconds": round(time.perf_counter() - start, 3),
    }


def areas_path(readings_path: Path) -> Path:
    """Every area found on every page, with the ones Patram rejected."""
    return readings_path.with_name(readings_path.stem + ".areas.jsonl")


def _page_areas(reader: Reader, page: Image.Image, page_id: str, path: Path, saved: dict[str, list[dict]],
                run: dict) -> list[dict]:
    """Areas of one page: marked by hand, or saved before, or searched now and saved at once."""
    marked = reader.marked_areas(page_id)
    if marked is not None:
        return marked
    if page_id not in saved:
        areas = reader.find_areas(page, page_id)
        with path.open("a", encoding="utf-8") as file:
            file.write(to_line({**run, "page": page_id, "areas": areas}))
        return areas
    return saved[page_id]


def read_pdf(pdf_path: Path, source_link: str, reader: Reader, out_path: Path,
             straighten_first: bool = False, on_page: Callable[[int], None] = lambda _: None) -> list[dict]:
    """Read every graph, saving after each one. Graphs already saved are skipped.

    straighten_first: turn the image straight before Patram sees it. The Kaggle test decides if this helps.
    """
    rows = load_readings(out_path)
    if any(row["straightened"] != straighten_first for row in rows):
        raise ValueError(f"{out_path} was made with the other straightening setting. Use a new file.")
    pdf_hash = fingerprint(pdf_path)
    run = {"reader": reader.name, "pdf_sha256": pdf_hash, "source_link": source_link}
    area_rows = load_readings(areas_path(out_path))
    if any({name: row[name] for name in run} != run for row in [*rows, *area_rows]):
        raise ValueError(f"{out_path} was made by a different reader or PDF, or has another source link. "
                         "Use a new file.")
    save_all(out_path, rows)  # drops a cut-off last line before we add more
    save_all(areas_path(out_path), area_rows)
    saved_areas = {row["page"]: row["areas"] for row in area_rows}
    done = {row["graph_id"]: row["box"] for row in rows}
    with out_path.open("a", encoding="utf-8") as file:
        for page_number, page in render_pages(pdf_path):
            on_page(page_number)
            page_id = f"{Path(pdf_path).stem}-p{page_number:03d}"
            areas = _page_areas(reader, page, page_id, areas_path(out_path), saved_areas, run)
            boxes = [tuple(area["box"]) for area in areas if area["kind"] in GRAPH_KINDS]
            for index, box in enumerate(boxes, start=1):
                graph_id = f"{page_id}-g{index}"
                if graph_id in done:
                    if done[graph_id] != list(box):
                        raise ValueError(f"{graph_id} was already read with another box. Use a new file.")
                    continue
                row = {**read_graph(reader, page, box, graph_id, straighten_first),
                       "source_link": source_link, "page": page_number,
                       "pdf_sha256": pdf_hash}
                file.write(to_line(row))
                file.flush()
                rows = [*rows, row]
    return rows


def _to_value(whole: WholeReading, series: str, category: str) -> Value:
    number = whole.values[(series, category)]
    if number is None:
        return Value(series, category, None, "not_reliable", "The reader could not read this value clearly.")
    return Value(series, category, number, "not_checked", NOT_CHECKED)


def check_rows(pdf_path: Path, rows: list[dict], read_text: ReadText) -> dict[str, tuple[Value, ...]]:
    """Measure every graph on the original page and compare with Patram: graph id -> checked values."""
    if {row["pdf_sha256"] for row in rows} - {fingerprint(pdf_path)}:
        raise ValueError(f"{pdf_path} is not the PDF these readings came from.")
    checks = {}
    for number, page in render_pages(pdf_path, {row["page"] for row in rows}):
        for row in (row for row in rows if row["page"] == number):
            try:
                whole = parse_whole(row["whole_raw"])
            except ReadingError:
                continue  # build_records reports the reason
            checks[row["graph_id"]] = check_graph(page.crop(row["box"]), whole, read_text)
    return checks


def _build_record(row: dict, checked: tuple[Value, ...] | None) -> GraphRecord:
    shared = {"id": row["graph_id"], "source_link": row["source_link"],
              "page": row["page"], "is_mock": row["is_mock"]}
    try:
        whole = parse_whole(row["whole_raw"])
    except ReadingError as error:
        return GraphRecord(**shared, graph_type=None, title="", x_axis=Axis(), y_axis=Axis(), series=(),
                           categories=(), values=(), status="failed", reason=str(error))
    values = checked or tuple(_to_value(whole, s, c) for s in whole.series for c in whole.categories)
    return GraphRecord(**shared, graph_type=whole.graph_type, title=whole.title, x_axis=whole.x_axis,
                       y_axis=whole.y_axis, series=whole.series, categories=whole.categories,
                       values=values, status="checked" if checked else "not_checked",
                       reason="" if checked else NOT_CHECKED)


def build_records(rows: list[dict], checks: dict[str, tuple[Value, ...]] | None = None) -> list[GraphRecord]:
    """Without checks every number stays "not_checked" and is never shown."""
    return [_build_record(row, (checks or {}).get(row["graph_id"])) for row in rows]
'''
FILES['chhoo/placed.py'] = r'''"""Printed numbers matched by place and colour, for graphs where the bars or points cannot be measured.

A number is used only if the OCR tool read exactly Patram's number, and it stands where that category stands: its distance to
the category name, or its step from the other numbers, is the same all along the graph. With two or more series the colour next
to the number must also be the legend colour of that series, and of no other. The number itself is never taken from the OCR tool.
It cannot see a label that is printed at the wrong bar in the book.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from PIL import Image

from chhoo.colours import to_lab
from chhoo.ocr import ReadText, Text, find_name, plain, read_twice, words
from chhoo.parsing import WholeReading, parse_number
from chhoo.straighten import straighten

MIN_LABELS = 4  # fewer numbers do not show a pattern
MIN_PART = 0.7  # part of a series that must be found in place, else none of it is used
MAX_OFF = 0.2  # of the step between two categories
MIN_STEP = 1.0  # text heights
MIN_NAMES = 3  # category names needed to use them as anchors
SAME_COLOUR, OTHER_COLOUR = 14.0, 18.0  # colour distances: the same colour, and different from the background
MIN_FOUND = 0.25  # part of all values that must be on the graph, else it is a graph without printed numbers
MIN_PIXELS, CLEAR_WIN = 12, 3.0  # the right colour must win clearly
LOOK_AROUND = 1.5  # text heights above and below a number where its bar or point must be

Key = tuple[str, str]


@dataclass(frozen=True)
class Spot:
    text: Text
    number: float


def _numbers(texts: list[Text]) -> list[Spot]:
    parts = [part for text in texts for part in ([text] if parse_number(text.text) is not None else words(text))]
    return [Spot(part, number) for part in parts
            if not part.text.strip().endswith(".") and (number := parse_number(part.text)) is not None]


def _place(text: Text, across: bool) -> float:
    return text.x if across else text.y


def _anchors(texts: list[Text], names: tuple[str, ...], across: bool) -> dict[int, float]:
    """Places of the category names that stand on one common line, each found once there."""
    spots = [(index, spot) for index, name in enumerate(names) for spot in find_name(texts, name)]
    best: dict[int, float] = {}
    for _, line in spots:
        near = [(i, s) for i, s in spots if (abs(s.y - line.y) if across else abs(s.right - line.right)) <= line.height / 2]
        once = {i: _place(s, across) for i, s in near if sum(j == i for j, _ in near) == 1}
        ordered = [once[i] for i in sorted(once)]
        if len(once) > len(best) and ordered == sorted(ordered):
            best = once
    return best if len(best) >= MIN_NAMES else {}


def _by_names(found: dict[int, list[Spot]], anchors: dict[int, float], step: float, across: bool) -> dict[int, Spot]:
    """The numbers that stand at the same distance from their category names."""
    best: dict[int, Spot] = {}
    for index, spots in found.items():
        for spot in spots:
            if index not in anchors:
                continue
            distance = _place(spot.text, across) - anchors[index]
            if abs(distance) > step / 2:
                continue
            fits = {i: near[0] for i, others in found.items() if i in anchors and len(near := [
                s for s in others if abs(_place(s.text, across) - anchors[i] - distance) <= MAX_OFF * step]) == 1}
            best = max(best, fits, key=len)
    return best


def _by_steps(found: dict[int, list[Spot]], count: int, numbers: list[Spot]) -> dict[int, Spot]:
    """Without names: the numbers that stand at equal steps, in Patram's order, with no number before the first or after the last."""
    best: dict[int, Spot] = {}
    line = (0.0, 0.0)
    for i, j in combinations(sorted(found), 2):
        for a in found[i]:
            for b in found[j]:
                step = (b.text.x - a.text.x) / (j - i)
                if step < MIN_STEP * a.text.height:
                    continue
                start = a.text.x - i * step
                fits = {k: near[0] for k, others in found.items() if len(near := [
                    s for s in others if abs(s.text.x - start - k * step) <= MAX_OFF * step]) == 1}
                if len(fits) > len(best):
                    best, line = fits, (start, step)
    if not best:
        return {}
    for end in (-1, count):  # one more number in line: Patram's list may be shifted by one place
        place = line[0] + end * line[1]
        if any(abs(s.text.x - place) <= MAX_OFF * line[1] for s in numbers):
            return {}
    return best


def _swatch(lab: np.ndarray, name: Text) -> np.ndarray | None:
    """The colour just left of a legend name."""
    h = name.height
    rows = slice(max(0, round(name.y - 0.35 * h)), round(name.y + 0.35 * h) + 1)
    area = lab[rows, max(0, round(name.left - 2.6 * h)):max(0, round(name.left - 0.1 * h))].reshape(-1, 3)
    edge = lab[max(0, round(name.top - 0.3 * h)):max(1, round(name.top)), max(0, round(name.left)):round(name.right)].reshape(-1, 3)
    if not len(area) or not len(edge):
        return None
    coloured = area[np.linalg.norm(area - np.median(edge, axis=0), axis=1) > OTHER_COLOUR]
    if len(coloured) < MIN_PIXELS:
        return None
    near = [(np.linalg.norm(coloured - c, axis=1) < SAME_COLOUR).sum() for c in coloured[::max(1, len(coloured) // 60)]]
    centre = coloured[::max(1, len(coloured) // 60)][int(np.argmax(near))]
    return np.median(coloured[np.linalg.norm(coloured - centre, axis=1) < SAME_COLOUR], axis=0)


def _legend(lab: np.ndarray, texts: list[Text], series: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Legend colour of every series. Empty if one is missing or two are too much alike."""
    colours = {}
    for name in series:
        spots = find_name(texts, name) or [t for t in texts if plain(t.text).endswith(plain(name)) and len(plain(t.text)) == len(plain(name)) + 1]
        found = [colour for spot in spots if (colour := _swatch(lab, spot)) is not None]
        if len(found) != 1:
            return {}
        colours[name] = found[0]
    if any(np.linalg.norm(a - b) < 2 * SAME_COLOUR for a, b in combinations(colours.values(), 2)):
        return {}
    return colours


def _has_colour(lab: np.ndarray, text: Text, name: str, colours: dict[str, np.ndarray]) -> bool:
    """Look behind the number first, because it can stand on its marker. Only if there is no legend colour, look above and below."""
    h = text.height
    for up_down, side in ((0.0, (text.right - text.left) / 2), (LOOK_AROUND * h, 0.5 * h)):
        area = lab[max(0, round(text.top - up_down)):round(text.bottom + up_down) + 1,
                   max(0, round(text.x - side)):round(text.x + side) + 1].reshape(-1, 3)
        seen = {other: int((np.linalg.norm(area - colour, axis=1) < SAME_COLOUR).sum()) for other, colour in colours.items()}
        if max(seen.values()) >= MIN_PIXELS:
            return seen[name] >= MIN_PIXELS and all(seen[name] >= CLEAR_WIN * n for other, n in seen.items() if other != name)
    return False


def numbers_on_graph(image: Image.Image, whole: WholeReading, read_text: ReadText) -> set[Key]:
    """The values of Patram that the OCR tool also read somewhere on the graph, at least as often as Patram uses them.

    An axis number or a name that is a number must be found one time more, so a number that stands only there does not count.
    This says nothing about the place of the number.
    """
    straight, _ = straighten(image)
    seen = Counter(spot.number for spot in _numbers(read_twice(straight, read_text)))
    names = (parse_number(name) for name in (*whole.series, *whole.categories, whole.title))
    needed = Counter(value for value in whole.values.values() if value is not None)
    needed.update(float(number) for number in (*whole.y_axis.ticks, *names) if number is not None)
    kept = {key for key, value in whole.values.items() if value is not None and seen[value] >= needed[value]}
    return kept if len(kept) >= MIN_FOUND * len(whole.values) else set()  # a graph that prints its numbers prints most of them


def place_numbers(image: Image.Image, whole: WholeReading, read_text: ReadText) -> set[Key]:
    """The values of Patram that the OCR tool also read, at the right place and colour."""
    straight, _ = straighten(image)
    texts = read_twice(straight, read_text)
    numbers, lab = _numbers(texts), to_lab(np.asarray(straight.convert("RGB")))
    colours = _legend(lab, texts, whole.series) if len(whole.series) > 1 else {}
    if len(whole.series) > 1 and not colours:
        return set()
    kept: set[Key] = set()
    used: list[Text] = []
    for name in whole.series:
        values = {i: whole.values[(name, c)] for i, c in enumerate(whole.categories) if whole.values[(name, c)] is not None}
        found = {i: spots for i, value in values.items()
                 if (spots := [s for s in numbers if s.number == value and (not colours or _has_colour(lab, s.text, name, colours))])}
        best: dict[int, Spot] = {}
        for across in (True, False):
            anchors = _anchors(texts, whole.categories, across)
            steps = [(b - a) / (j - i) for (i, a), (j, b) in zip(sorted(anchors.items()), sorted(anchors.items())[1:])]
            if anchors and min(steps) > 0:
                fits = _by_names(found, anchors, min(steps), across)
            elif across:  # downwards the steps prove nothing: the numbers of a straight rising line also stand at equal heights
                fits = _by_steps(found, len(whole.categories), numbers)
            else:
                fits = {}
            best = max(best, fits, key=len)
        if len(best) < max(MIN_LABELS, MIN_PART * len(values)):
            continue
        kept |= {(name, whole.categories[i]) for i in best}
        used += [spot.text for spot in best.values()]
    return kept if len({id(t) for t in used}) == len(used) else set()
'''
FILES['chhoo/printed.py'] = r'''"""Numbers printed at the bars or points. Used only where the pixels cannot be measured.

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
'''
FILES['chhoo/readers.py'] = r'''"""One Reader interface. MockReader is here; PatramReader is in patram_reader.py."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from PIL import Image

GRAPH_KINDS = ("bar", "line", "marked by hand")

Box = tuple[int, int, int, int]  # left, top, right, bottom in page pixels


class Reader(ABC):
    name: str
    is_mock: bool

    @abstractmethod
    def find_areas(self, page: Image.Image, page_id: str) -> list[dict]:
        """Every picture found on the page: {"box", "kind", ...}. Areas that are not graphs are kept too."""

    @abstractmethod
    def read_whole(self, image: Image.Image, graph_id: str) -> str:
        """The one JSON question: the raw answer for the whole graph."""

    @abstractmethod
    def read_value(self, image: Image.Image, graph_id: str, series: str, category: str) -> str:
        """A direct question about one doubtful bar or point. Only a warning sign, never proof."""

    def marked_areas(self, page_id: str) -> list[dict] | None:
        """Boxes marked by hand for this page. They replace the automatic search."""
        return None

    def details(self) -> dict:
        """Facts about this run, such as the GPU name, saved with every reading."""
        return {}


class MockReader(Reader):
    """Returns saved MOCK answers. It never looks at the image."""

    name = "mock"
    is_mock = True

    def __init__(self, answers_path: Path) -> None:
        self._answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))

    def find_areas(self, page: Image.Image, page_id: str) -> list[dict]:
        return [{"box": box, "kind": "marked by hand"} for box in self._answers["pages"][page_id]]

    def read_whole(self, image: Image.Image, graph_id: str) -> str:
        return self._answers["graphs"][graph_id]["whole"]

    def read_value(self, image: Image.Image, graph_id: str, series: str, category: str) -> str:
        return self._answers["graphs"][graph_id]["direct"][series][category]
'''
FILES['chhoo/results.py'] = r'''"""Count the results. Used by evaluate.py and by the Kaggle run. A missing result says NOT MEASURED YET."""
from __future__ import annotations

from dataclasses import astuple, dataclass
from pathlib import Path
from statistics import mean, median

from chhoo.ocr import plain
from chhoo.parsing import ReadingError, WholeReading, parse_whole
from chhoo.pipeline import load_readings
from chhoo.readers import GRAPH_KINDS
from chhoo.schema import Value
from chhoo.summary import TOLERANCE_FRACTION
from chhoo.synthetic import SPECS, Spec, truth_of

MISSING = "NOT MEASURED YET"
GPU_PRICE = 0.70  # US dollars for one hour of two NVIDIA T4: 2 x $0.35, Google Cloud list price seen on 27 Dec 2026
MIN_OVERLAP = 0.5  # of two boxes, to call them the same graph
ROUNDING = 1e-9

Key = tuple[str, str]


@dataclass(frozen=True)
class Tally:
    """Counts of values. hidden: Patram was correct, but the checks hid the number."""
    values: int = 0
    correct: int = 0
    wrong: int = 0
    hidden: int = 0

    def __add__(self, other: Tally) -> Tally:
        return Tally(*(a + b for a, b in zip(astuple(self), astuple(other))))


def right_answer(answer: float, true: float, allowed: float) -> bool:
    return abs(answer - true) <= allowed + ROUNDING


def tally(truth: dict[Key, float], patram: dict[Key, float | None], checked: tuple[Value, ...], allowed: float) -> tuple[Tally, Tally]:
    """(Patram alone, Patram with our checks). Alone: every number it gives is shown."""
    shown = {(v.series, v.category): v.value for v in checked if v.is_confirmed}
    good = {key for key, true in truth.items() if patram.get(key) is not None and right_answer(patram[key], true, allowed)}
    answered = sum(patram.get(key) is not None for key in truth)
    kept = sum(key in shown for key in truth)
    correct = sum(key in shown for key in good)
    return (Tally(len(truth), len(good), answered - len(good), 0),
            Tally(len(truth), correct, kept - correct, len(good) - correct))


def try_parse(raw: str) -> WholeReading | None:
    try:
        return parse_whole(raw)
    except ReadingError:
        return None


# ---------- true values typed by a person ----------

def label_truth(label: dict) -> tuple[dict[Key, float], float]:
    """(true values, allowed error). Without axis numbers the number must be exact, because it was printed."""
    keys = [(s, c) for s in label["series"] for c in label["categories"]]
    allowed = TOLERANCE_FRACTION * (label["axis"][1] - label["axis"][0]) if label["axis"] else 0.0
    return {key: value for key, value in zip(keys, label["values"]) if value is not None}, allowed


def _same_name(wanted: str, names: tuple[str, ...], place: int) -> tuple[str, bool]:
    """(name in the reading, is it the same name). Another name is looked up by its place: first or last."""
    for name in names:
        if plain(name) == plain(wanted):
            return name, True
    return names[place], not wanted and len(names) == 1


def score_label(label: dict, row: dict | None, checked: tuple[Value, ...]) -> tuple[Tally, Tally]:
    """Compare up to four true values with one reading. A right number under a wrong name is wrong."""
    truth, allowed = label_truth(label)
    whole = try_parse(row["whole_raw"]) if row else None
    if whole is None:
        return Tally(len(truth)), Tally(len(truth))
    answers = {(v.series, v.category): v for v in checked}
    alone = with_checks = Tally()
    for (series, category), true in truth.items():
        name, same_series = _same_name(series, whole.series, -1 if series == label["series"][1] != label["series"][0] else 0)
        word, same_category = _same_name(category, whole.categories, 0 if category == label["categories"][0] else -1)
        key, wanted = (name, word), true if same_series and same_category else float("inf")
        one = tally({key: wanted}, whole.values, (answers[key],) if key in answers else (), allowed)
        alone, with_checks = alone + one[0], with_checks + one[1]
    return alone, with_checks


def find_box(rows: list[dict], box: list[int]) -> dict | None:
    """The reading whose box covers the same place."""
    def overlap(row: dict) -> float:
        a = row["box"]
        shared = max(0, min(a[2], box[2]) - max(a[0], box[0])) * max(0, min(a[3], box[3]) - max(a[1], box[1]))
        both = (a[2] - a[0]) * (a[3] - a[1]) + (box[2] - box[0]) * (box[3] - box[1]) - shared
        return shared / both
    best = max(rows, key=overlap, default=None)
    return best if best is not None and overlap(best) >= MIN_OVERLAP else None


def compare_lines(alone: Tally, with_checks: Tally) -> list[str]:
    n = alone.values
    return [f"  {'':34}Patram alone   Patram + our checks",
            f"  {'Wrong numbers shown':34}{alone.wrong:>5} of {n:<6}{with_checks.wrong:>5} of {n}",
            f"  {'Correct numbers shown':34}{alone.correct:>5} of {n:<6}{with_checks.correct:>5} of {n}",
            f"  {'Correct numbers hidden by mistake':34}{alone.hidden:>5} of {n:<6}{with_checks.hidden:>5} of {n}"]


# ---------- the Kaggle run ----------

def synthetic_number(row: dict) -> int:
    return int(row["graph_id"].split("-p")[1][:3])


def truth_for(spec: Spec, whole: WholeReading | None) -> dict[Key, float]:
    """A graph with one series has no legend, so its name is not on the picture and any name is right."""
    truth = truth_of(spec)
    if whole and len(whole.series) == 1 and len(spec.values) == 1:
        return {(whole.series[0], category): value for (_, category), value in truth.items()}
    return truth


def alone_on_synthetic(row: dict, number: int) -> Tally:
    spec, whole = SPECS[number - 1], try_parse(row["raw"])
    allowed = TOLERANCE_FRACTION * (spec.ticks[-1] - spec.ticks[0])
    return tally(truth_for(spec, whole), whole.values if whole else {}, (), allowed)[0]


def damage_lines(rows: list[dict]) -> list[str]:
    from chhoo.gpu_run import COVERED, DAMAGE
    lines = ["Damage tests: Patram alone on one graph with 8 values, clean and damaged"]
    if not rows:
        return [*lines, f"  {MISSING}"]
    for row in rows:
        if row["question"] != "json":
            lines += [f"  {row['image']}, {row['question']} question about the covered bar ({', '.join(COVERED)}): {row['raw'][:120]!r}"]
            continue
        found = alone_on_synthetic(row, DAMAGE[row["image"].removesuffix(", straightened")])
        lines += [f"  {row['image']}: {found.correct} of {found.values} correct, {found.wrong} wrong, {row['seconds']:.0f} s"]
    return lines


def benchmark_lines(rows: list[dict]) -> list[str]:
    lines = ["Public benchmark: ChartQA, bar and line charts only (GPL-3.0, read at run time, not copied)"]
    if not rows:
        return [*lines, f"  {MISSING}"]
    lines += [f"  Patram alone: {sum(r['right'] for r in rows)} of {len(rows)} right (numbers may be 5% off, the usual ChartQA rule)"]
    for name, values in (("part", ("human", "augmented")), ("kind", ("bar", "line"))):
        some = [(v, [r["right"] for r in rows if r[name] == v]) for v in values]
        lines += ["  " + ", ".join(f"{v}: {sum(right)} of {len(right)}" for v, right in some if right)]
    return [*lines, f"  Middle response time: {median(r['seconds'] for r in rows):.1f} s",
            "  Patram may have seen ChartQA in training, so this can be too good. Our checks are not part of this test."]


def precision_lines(full: list[dict], four: list[dict], loads: list[dict]) -> list[str]:
    lines = ["4-bit or full weights, Patram alone on the same synthetic graphs"]
    errors = [row["error"] for row in loads if row["precision"] == "4-bit" and "error" in row]
    same = {row["graph_id"] for row in full} & {row["graph_id"] for row in four}
    if not same:
        return [*lines, f"  {MISSING}" + (f" (4-bit did not run: {errors[-1]})" if errors else "")]
    lines += [f"  {len(same)} graphs"]
    for name, rows in (("full", full), ("4-bit", four)):
        rows = [row for row in rows if row["graph_id"] in same]
        found = sum((alone_on_synthetic(row, synthetic_number(row)) for row in rows), Tally())
        peaks = [sum(row["peak_gib"]) for row in loads if row["precision"] == name and "peak_gib" in row]
        memory = f"{max(peaks):.1f} GiB" if peaks else MISSING
        lines += [f"  {name}: {found.correct} of {found.values} values correct, {found.wrong} wrong, "
                  f"{mean(row['seconds'] for row in rows):.1f} s for each graph, highest GPU memory {memory}"]
    return lines


def cost_per_1000_pages(pages_per_minute: float) -> float:
    return 1000 / pages_per_minute / 60 * GPU_PRICE


def speed_lines(areas: list[dict], readings: list[dict]) -> list[str]:
    """Only the test pages. Loading the model is not counted."""
    lines = ["Speed and cost on the test pages (loading the model is not counted)"]
    areas, readings = ([row for row in rows if row.get("group") == "test"] for rows in (areas, readings))
    if not areas or not readings:
        return [*lines, f"  {MISSING}"]
    total = sum(r["heron_seconds"] + sum(a["seconds"] for a in r["areas"]) for r in areas) + sum(r["seconds"] for r in readings)
    speed = 60 * len(areas) / total
    direct = [answer["seconds"] for row in readings for answer in row["direct"]]
    return [*lines, f"  {len(areas)} pages in {total:.0f} seconds: {speed:.2f} pages for each minute",
            f"  Middle response time: {median(r['whole_seconds'] for r in readings):.1f} s for a whole graph"
            + (f", {median(direct):.1f} s for one direct question" if direct else ""),
            "  Cost for 1,000 pages = 1000 / pages per minute / 60 x price of one hour",
            f"    1000 / {speed:.2f} / 60 x ${GPU_PRICE:.2f} = ${cost_per_1000_pages(speed):.2f}",
            "  Price: two NVIDIA T4 at $0.35 each for one hour, Google Cloud list price on 27 Dec 2026, computer not included."
            " Kaggle itself was free."]


def kaggle_summary(folder: Path) -> str:
    """The short text at the end of the Kaggle run. Real graphs are counted later, with the true values typed by a person."""
    rows = {name: load_readings(folder / f"{name}.jsonl") for name in (
        "damage", "readings.areas", "readings", "synthetic_full", "synthetic_4bit", "benchmark", "loads")}
    kinds = [area["kind"] for row in rows["readings.areas"] for area in row["areas"]]
    lines = [f"Pages searched: {len(rows['readings.areas'])}. Pictures found: {len(kinds)}, "
             f"bar or line graphs: {sum(kind in GRAPH_KINDS for kind in kinds)}. Graphs read: {len(rows['readings'])}."]
    for part in (damage_lines(rows["damage"]), benchmark_lines(rows["benchmark"]),
                 precision_lines(rows["synthetic_full"], rows["synthetic_4bit"], rows["loads"]),
                 speed_lines(rows["readings.areas"], rows["readings"])):
        lines += ["", *part]
    return "\n".join(lines)
'''
FILES['chhoo/schema.py'] = r'''"""The JSON format for one graph. Bad records cannot be created."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

GRAPH_TYPES = ("bar", "line")
# not_checked: read, but Stage 3 checks have not run.  accepted: passed the checks.
# not_reliable: doubtful, so the number is removed.
# printed: not measured, but the OCR tool and Patram read the same number printed at the same bar or point.
# found: the OCR tool also read this number on the graph, but nothing could check that it belongs to this bar or point.
VALUE_STATUSES = ("not_checked", "accepted", "printed", "found", "not_reliable")
# failed: the whole graph could not be read.
GRAPH_STATUSES = ("not_checked", "checked", "failed")


@dataclass(frozen=True)
class Axis:
    label: str = ""
    unit: str = ""
    ticks: tuple[float, ...] = ()


@dataclass(frozen=True)
class Value:
    series: str
    category: str
    value: float | None
    status: str
    reason: str

    def __post_init__(self) -> None:
        if self.status not in VALUE_STATUSES:
            raise ValueError(f"Unknown value status: {self.status!r}")
        if self.status == "not_reliable":
            if self.value is not None:
                raise ValueError("A not_reliable value must be empty, not a number")
            if not self.reason:
                raise ValueError("A not_reliable value needs a reason")
        elif isinstance(self.value, bool) or not isinstance(self.value, (int, float)) or not math.isfinite(self.value):
            raise ValueError(f"A value with status {self.status} needs a number")
        elif self.status in ("printed", "found") and not self.reason:
            raise ValueError(f"A {self.status} value needs a reason")

    @property
    def is_confirmed(self) -> bool:
        """The number and its place passed a check."""
        return self.status in ("accepted", "printed")

    @property
    def is_shown(self) -> bool:
        """The page gives this number, with a warning if its place is not checked."""
        return self.is_confirmed or self.status == "found"


@dataclass(frozen=True)
class GraphRecord:
    id: str
    source_link: str
    page: int
    graph_type: str | None
    title: str
    x_axis: Axis
    y_axis: Axis
    series: tuple[str, ...]
    categories: tuple[str, ...]
    values: tuple[Value, ...]
    status: str
    reason: str
    is_mock: bool

    def __post_init__(self) -> None:
        if self.status not in GRAPH_STATUSES:
            raise ValueError(f"Unknown graph status: {self.status!r}")
        if self.status == "failed":
            if self.values or not self.reason:
                raise ValueError("A failed graph needs a reason and must have no values")
            return
        if self.graph_type not in GRAPH_TYPES:
            raise ValueError(f"Unsupported graph type: {self.graph_type!r}")
        expected = sorted((s, c) for s in self.series for c in self.categories)
        if not expected or len(set(expected)) != len(expected) or sorted((v.series, v.category) for v in self.values) != expected:
            raise ValueError("Need exactly one value for every series and category")
        if self.status == "checked" and any(v.status == "not_checked" for v in self.values):
            raise ValueError("A checked graph cannot contain unchecked values")


def record_to_dict(record: GraphRecord) -> dict:
    return asdict(record)


def _axis_from_dict(data: dict) -> Axis:
    return Axis(data["label"], data["unit"], tuple(data["ticks"]))


def record_from_dict(data: dict) -> GraphRecord:
    return GraphRecord(**{
        **data,
        "x_axis": _axis_from_dict(data["x_axis"]),
        "y_axis": _axis_from_dict(data["y_axis"]),
        "series": tuple(data["series"]),
        "categories": tuple(data["categories"]),
        "values": tuple(Value(**value) for value in data["values"]),
    })
'''
FILES['chhoo/straighten.py'] = r'''"""Find how much a graph is tilted, and turn it straight."""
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
'''
FILES['chhoo/summary.py'] = r'''"""Plain-code summaries. A fact is stated only if no unknown value could make it wrong."""
from __future__ import annotations

from itertools import pairwise

from chhoo.schema import GraphRecord, Value

TOLERANCE_FRACTION = 0.02  # accepted values may be wrong by this part of the axis range


def _missing(values: tuple[Value, ...]) -> int:
    return sum(not value.is_shown for value in values)


def _all_printed(values: tuple[Value, ...]) -> bool:
    """Printed numbers are exact, also if their place is not checked."""
    return all(value.status in ("printed", "found") for value in values)


def _and(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _checked_part(record: GraphRecord) -> str:
    """How sure the numbers are. A printed number is never called checked."""
    total, missing = len(record.values), _missing(record.values)
    printed = sum(value.status == "printed" for value in record.values)
    found = sum(value.status == "found" for value in record.values)
    checked = total - missing - printed - found
    if missing == total:
        return f"but none of the {total} values could be checked"
    if checked == total:
        return f"and all {total} values were checked"
    if printed == total:
        return f"and all {total} values are printed on the graph, not measured"
    if found == total:
        return f"and all {total} values were found on the graph, but nobody checked if they are at the right place"
    if not printed and not found:
        return f"but {missing} of {total} values could not be checked"
    parts = [f"{checked} {'was' if checked == 1 else 'were'} checked"] if checked else []
    parts += [f"{printed} {'is' if printed == 1 else 'are'} printed on the graph, not measured"] if printed else []
    parts += [f"{found} {'was' if found == 1 else 'were'} found on the graph, but the place was not checked"] if found else []
    parts += [f"{missing} could not be checked"] if missing else []
    return f"and of its {total} values " + (", ".join(parts[:-1]) + f", and {parts[-1]}" if len(parts) > 1 else parts[0])


def summary_sentence(record: GraphRecord) -> str:
    subject = record.title or record.y_axis.label or "unnamed data"
    names = f" for {_and(list(record.series))}" if len(record.series) > 1 else ""
    first, last = record.categories[0], record.categories[-1]
    span = f", from {first} to {last}" if first != last else ""
    return f"This {record.graph_type} graph shows {subject}{names}{span}, {_checked_part(record)}."


def _smallest_sure_gap(record: GraphRecord) -> float | None:
    """Two measured values can each be off by the tolerance, so they must differ by twice that."""
    ticks = record.y_axis.ticks
    return 2 * TOLERANCE_FRACTION * (max(ticks) - min(ticks)) if len(ticks) > 1 else None


def _extreme(values: tuple[Value, ...], gap: float, unit: str, highest: bool) -> str:
    """gap 0 means the numbers are printed, so they are exact."""
    word, pick = ("highest", max) if highest else ("lowest", min)
    best = pick(value.value for value in values)
    close = [value.category for value in values if abs(value.value - best) <= gap]
    if len(close) == 1 or gap == 0:
        return f"{word.capitalize()}: {_and(close)}, {'about ' if gap else ''}{best:.15g}{f' {unit}' if unit else ''}."
    return f"{_and(close)} are too close to say which is {word}."


def _is_ordered(record: GraphRecord) -> bool:
    if record.graph_type == "line":
        return True
    if not all(category.isdecimal() for category in record.categories):
        return False
    return all(int(a) < int(b) for a, b in pairwise(record.categories))


def _trend(values: tuple[Value, ...], gap: float) -> str:
    steps = [b.value - a.value for a, b in pairwise(values)]
    rises, falls = [step > gap for step in steps], [step < -gap for step in steps]
    if all(rises):
        return "It rises at every step."
    if all(falls):
        return "It falls at every step."
    if any(rises) and any(falls):
        return "It goes up and down."
    return "Some changes are too small to be sure of the trend."


def _series_facts(record: GraphRecord, series: str) -> str:
    by_category = {value.category: value for value in record.values if value.series == series}
    values = tuple(by_category[category] for category in record.categories)  # order matters for the trend
    gap = 0.0 if _all_printed(values) else _smallest_sure_gap(record)
    if _missing(values):
        return ("The highest, the lowest and the trend are not given, "
                "because some values could not be checked.")
    if gap is None or len(values) < 2:
        return "The highest, the lowest and the trend are not given."
    unit = record.y_axis.unit
    facts = [_extreme(values, gap, unit, highest=True), _extreme(values, gap, unit, highest=False)]
    warning = ["This is right only if the AI put every number at the right place."] if any(v.status == "found" for v in values) else []
    return " ".join([*facts, *([_trend(values, gap)] if _is_ordered(record) else []), *warning])


def key_facts(record: GraphRecord) -> list[str]:
    """One text per series. A missing value only hides the facts of its own series."""
    if len(record.series) == 1:
        return [_series_facts(record, record.series[0])]
    return [f"{series}. {_series_facts(record, series)}" for series in record.series]
'''
FILES['chhoo/synthetic.py'] = r'''"""Draw SYNTHETIC graphs with known, invented values, and put them in a PDF."""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle
from PIL import Image, ImageDraw, ImageFont

from chhoo.pipeline import PAGE_DPI
from chhoo.straighten import rotate

NOTE = "SYNTHETIC: all values are invented for testing. This is not real-world data."
FIGURE_INCHES = (6.4, 4.4)
PAGE_SIZE = (1240, 1754)  # A4 at 150 dpi
GRAPH_POSITION = (140, 300)
BLUR_SIGMA = 2.0
GROUP_WIDTH = 0.7
INK_WIDTH = 1.25  # ink width as a multiple of the bar width
COLOURS = ("#4477aa", "#ddaa33")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri")


@dataclass(frozen=True)
class Ink:
    """A blob drawn over one bar, from `low` to `high` on the value axis."""
    series: str
    category: str
    low: float
    high: float
    shape: str = "ellipse"
    same_colour_as_bar: bool = False


@dataclass(frozen=True)
class Style:
    colours: tuple[str, ...] = COLOURS
    outline: bool = True
    grid: bool = True
    font_size: float = 10
    inches: tuple[float, float] = FIGURE_INCHES
    background: str = "white"
    value_axis: bool = True  # False: no numbers on the value axis, as in many government reports


@dataclass(frozen=True)
class Spec:
    graph_type: str
    title: str
    x_label: str
    y_label: str
    unit: str
    ticks: tuple[float, ...]
    categories: tuple[str, ...]
    values: dict[str, tuple[float, ...]]
    kinds: tuple[str, ...]
    ink: Ink | None = None
    tilt: float = 0  # degrees anticlockwise
    style: Style = Style()


# The graph from the real Patram test on 26 Dec 2026, redrawn from its values.
# The original image is gone, so the size and place of the ink are our guess.
LITERACY = Spec("bar", "Literacy Rate in a State", "Census year", "Literacy rate", "%",
                tuple(range(0, 91, 10)), ("1981", "1991", "2001", "2011"),
                {"Boys": (47, 58, 71, 77), "Girls": (23, 31, 46, 62)}, ("unlabelled", "double-bar"))
LITERACY_INK = Ink("Girls", "2001", 30, 58)

SPECS: tuple[Spec, ...] = (
    Spec("bar", "Rainfall in a town", "Month", "Rainfall", "mm", (0, 20, 40, 60, 80, 100), MONTHS,
         {"Rainfall": (12, 18, 35, 47, 64, 91)}, ("labelled",)),
    Spec("bar", "Students in each class", "Class", "Students", "", (0, 10, 20, 30, 40, 50),
         ("VI", "VII", "VIII", "IX", "X"), {"Students": (42, 38, 45, 31, 27)}, ("unlabelled",)),
    Spec("bar", "Wheat harvest", "Year", "Harvest", "tonnes", (0, 1, 2, 3, 4, 5),
         ("2019", "2020", "2021", "2022"), {"Harvest": (2.4, 3.1, 2.8, 4.3)}, ("labelled", "decimals")),
    Spec("bar", "Literacy rate", "District", "Literacy", "%", (50, 60, 70, 80, 90, 100),
         ("A", "B", "C", "D"), {"Literacy": (68, 74, 81, 93)}, ("unlabelled", "axis-not-from-zero")),
    Spec("line", "Temperature in a week", "Day", "Temperature", "°C", (0, 10, 20, 30, 40), DAYS,
         {"Temperature": (22, 25, 31, 28, 24)}, ("labelled", "line")),
    Spec("line", "Height of a plant", "Week", "Height", "cm", (0, 5, 10, 15, 20, 25),
         ("1", "2", "3", "4", "5", "6"), {"Height": (3, 6, 10, 15, 19, 22)}, ("unlabelled", "line")),
    Spec("line", "Runs in two matches", "Overs", "Runs", "", (0, 50, 100, 150, 200),
         ("5", "10", "15", "20"), {"Team A": (38, 85, 120, 176), "Team B": (45, 72, 134, 158)},
         ("unlabelled", "line", "double-line")),
    Spec("bar", "Boys and girls in a school", "Year", "Children", "", (0, 100, 200, 300, 400),
         ("2021", "2022", "2023"), {"Boys": (210, 245, 280), "Girls": (190, 255, 310)},
         ("labelled", "double-bar")),
    Spec("bar", "Rice and wheat sold", "Month", "Sales", "kg", (0, 20, 40, 60, 80), MONTHS[:4],
         {"Rice": (55, 48, 62, 70), "Wheat": (33, 41, 37, 52)}, ("unlabelled", "double-bar")),
    Spec("bar", "Favourite sport", "Sport", "Votes", "", (0, 5, 10, 15, 20, 25),
         ("Cricket", "Football", "Kabaddi", "Hockey"), {"Votes": (23, 14, 18, 9)},
         ("labelled", "tilted"), tilt=3),
    Spec("line", "Water level in a tank", "Hour", "Level", "cm", (0, 20, 40, 60, 80, 100),
         ("1", "2", "3", "4", "5"), {"Level": (90, 74, 55, 41, 22)}, ("unlabelled", "line", "tilted"),
         tilt=3),
    Spec("bar", "Trees planted", "Year", "Trees", "", (0, 50, 100, 150, 200, 250),
         ("2020", "2021", "2022", "2023"), {"Trees": (120, 165, 140, 230)}, ("labelled", "blurred")),
    Spec("line", "Winter night temperature", "Night", "Temperature", "°C", (-10, -5, 0, 5, 10), DAYS,
         {"Temperature": (4, 1, -3, -6, 2)}, ("unlabelled", "line", "blurred", "negative")),
    Spec("bar", "Books read in a week", "Day", "Books", "", (0, 2, 4, 6, 8, 10), DAYS,
         {"Books read": (4, 7, 5, 8, 6)}, ("labelled", "ink"),
         ink=Ink("Books read", "Thu", 1, 9.8, shape="rectangle")),
    # The same graph with one kind of damage at a time, then together.
    LITERACY,
    replace(LITERACY, kinds=(*LITERACY.kinds, "tilted"), tilt=2),
    replace(LITERACY, kinds=(*LITERACY.kinds, "blurred")),
    replace(LITERACY, kinds=(*LITERACY.kinds, "tilted", "blurred", "ink"), tilt=2, ink=LITERACY_INK),
    replace(LITERACY, kinds=(*LITERACY.kinds, "ink", "same-colour-ink"),
            ink=replace(LITERACY_INK, same_colour_as_bar=True)),
)


def _bar_offset(spec: Spec, index: int) -> float:
    return (index - (len(spec.values) - 1) / 2) * GROUP_WIDTH / len(spec.values)


def _draw_bars(ax, spec: Spec, printed: dict[str, tuple[float, ...]]) -> None:
    width = GROUP_WIDTH / len(spec.values)
    base = min(spec.ticks)
    for index, (name, row) in enumerate(spec.values.items()):
        heights = [value - base for value in row]
        positions = np.arange(len(row)) + _bar_offset(spec, index)
        bars = ax.bar(positions, heights, width, bottom=base, label=name, color=spec.style.colours[index],
                      edgecolor="black" if spec.style.outline else None)
        if "labelled" in spec.kinds:
            ax.bar_label(bars, labels=[f"{v:g}" for v in printed[name]], padding=2)


def _draw_lines(ax, spec: Spec, printed: dict[str, tuple[float, ...]]) -> None:
    for index, (name, row) in enumerate(spec.values.items()):
        ax.plot(range(len(row)), row, marker="o", label=name, color=spec.style.colours[index])
        if "labelled" in spec.kinds:
            for x, value in enumerate(row):
                ax.annotate(f"{printed[name][x]:g}", (x, value), xytext=(0, 7), textcoords="offset points", ha="center")


def _cover_with_ink(ax, spec: Spec, ink: Ink) -> None:
    index = list(spec.values).index(ink.series)
    x = spec.categories.index(ink.category) + _bar_offset(spec, index)
    width, height = INK_WIDTH * GROUP_WIDTH / len(spec.values), ink.high - ink.low
    colour = spec.style.colours[index] if ink.same_colour_as_bar else "black"
    if ink.shape == "ellipse":
        patch = Ellipse((x, (ink.low + ink.high) / 2), width, height, color=colour, zorder=10)
    else:
        patch = Rectangle((x - width / 2, ink.low), width, height, color=colour, zorder=10)
    ax.add_patch(patch)


def truth_of(spec: Spec) -> dict[Key, float]:
    return {(s, c): v for s, row in spec.values.items() for c, v in zip(spec.categories, row)}


def draw_graph(spec: Spec, printed: dict[str, tuple[float, ...]] | None = None) -> Image.Image:
    """printed: other numbers to print at the bars, for tests with labels at the wrong place."""
    with matplotlib.rc_context({**matplotlib.rcParamsDefault, "font.size": spec.style.font_size}):
        figure = Figure(figsize=spec.style.inches, dpi=PAGE_DPI, layout="constrained")
        ax = figure.subplots()
        ax.set_facecolor(spec.style.background)
        (_draw_bars if spec.graph_type == "bar" else _draw_lines)(ax, spec, printed or spec.values)
        ax.set_title(spec.title)
        ax.set_xlabel(spec.x_label)
        ax.set_ylabel(f"{spec.y_label} ({spec.unit})" if spec.unit else spec.y_label)
        ax.set_xticks(range(len(spec.categories)), spec.categories)
        ax.set_yticks(spec.ticks if spec.style.value_axis else [])
        ax.set_ylim(min(spec.ticks), max(spec.ticks))
        if spec.style.grid:
            ax.grid(axis="y", alpha=0.4)
        ax.set_axisbelow(True)
        if len(spec.values) > 1:
            ax.legend(loc="upper left")
        if spec.ink:
            _cover_with_ink(ax, spec, spec.ink)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=PAGE_DPI)
    return _damage(Image.open(buffer).convert("RGB"), spec)


def _damage(image: Image.Image, spec: Spec) -> Image.Image:
    turned = rotate(image, spec.tilt) if spec.tilt else image
    if "blurred" not in spec.kinds:
        return turned
    return Image.fromarray(cv2.GaussianBlur(np.asarray(turned), (0, 0), BLUR_SIGMA))


def _make_page(graph: Image.Image, number: int) -> Image.Image:
    page = Image.new("RGB", PAGE_SIZE, "white")
    page.paste(graph, GRAPH_POSITION)
    draw = ImageDraw.Draw(page)
    draw.text((140, 140), f"SYNTHETIC test page {number}. Invented values.", fill="black",
              font=ImageFont.load_default(28))
    return page


def _truth_entry(spec: Spec, image: Image.Image) -> dict:
    left, top = GRAPH_POSITION
    hidden = [[spec.ink.series, spec.ink.category]] if spec.ink else []
    return {
        "graph_type": spec.graph_type, "title": spec.title,
        "x_axis": {"label": spec.x_label, "unit": ""},
        "y_axis": {"label": spec.y_label, "unit": spec.unit, "ticks": list(spec.ticks)},
        "series": list(spec.values), "categories": list(spec.categories),
        "values": {name: list(row) for name, row in spec.values.items()},
        "kinds": list(spec.kinds), "tilt": spec.tilt, "unreadable": hidden,
        "box": [left, top, left + image.width, top + image.height],
    }


def make_synthetic(folder: Path, specs: tuple[Spec, ...] = SPECS) -> dict:
    """Write one PNG per graph, synthetic.pdf and truth.json. Return the truth."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pages, graphs = [], {}
    for number, spec in enumerate(specs, start=1):
        graph_id = f"synthetic-p{number:03d}-g1"
        image = draw_graph(spec)
        image.save(folder / f"{graph_id}.png")
        pages.append(_make_page(image, number))
        graphs[graph_id] = _truth_entry(spec, image)
    pages[0].save(folder / "synthetic.pdf", save_all=True, append_images=pages[1:], resolution=PAGE_DPI)
    truth = {"note": NOTE, "graphs": graphs}
    (folder / "truth.json").write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
    return truth
'''
FILES['data/graph_test_pages.json'] = r'''{
 "about": "Pages for testing automatic graph finding. Chosen by looking at small page previews, before Heron or Patram saw any test page.",
 "how_chosen": [
  "wm2023: every page with a clear bar or line graph is a test page. Pages 40 (bars mixed with a line), 43 and 135 (unusual graphs) are used for tuning.",
  "wm2023 page 179 is skipped because its graph is credited to UN Women. Map pages are skipped because the maps are credited to a private company.",
  "youth2022: test pages with graphs are every third graph page, so they were not hand-picked.",
  "Pages without graphs have pie or round charts, drawings, photos, tables or text."
 ],
 "documents": {
  "wm2023": {
   "title": "Women and Men in India 2023",
   "publisher": "National Statistical Office, MoSPI, Government of India",
   "url": "https://mospi.gov.in/sites/default/files/reports_and_publication/statistical_publication/Women_Men/mw23/CompetePublication_WM2023.pdf",
   "sha256": "fd8b54487c8e6da7984672c63179cbfe15102f9706311fb95989810ab8732e65"
  },
  "youth2022": {
   "title": "Youth in India 2022",
   "publisher": "National Statistical Office, MoSPI, Government of India",
   "url": "https://mospi.gov.in/sites/default/files/publication_reports/Youth_in_India_2022.pdf",
   "sha256": "7fa46135c2169e42b1bd39b7ec811f06660ad75d4bf5b3a66721580c6f8900ef"
  }
 },
 "test_with_graphs": {
  "wm2023": [
   28,
   29,
   30,
   42,
   70,
   72,
   95,
   96,
   102,
   137,
   153
  ],
  "youth2022": [
   42,
   49,
   54,
   61,
   65,
   68,
   78,
   86,
   89
  ]
 },
 "test_without_graphs": {
  "wm2023": [
   38,
   66,
   98,
   101,
   104,
   133,
   155,
   192
  ],
  "youth2022": [
   64,
   81
  ]
 },
 "tuning": {
  "wm2023": [
   40,
   43,
   93,
   135
  ],
  "youth2022": [
   45,
   51,
   59,
   80
  ]
 }
}
'''
FILES['data/observed/graph_areas_2026-12-27.jsonl'] = r'''{"page": "wm2023-p028", "size": [1265, 1817], "areas": [{"box": [143, 248, 484, 647], "score": 0.934, "kind": "other", "raw": "other", "seconds": 4.4}, {"box": [142, 954, 665, 1624], "score": 0.744, "kind": "other", "raw": "other", "seconds": 8.1}, {"box": [626, 954, 1150, 1623], "score": 0.791, "kind": "other", "raw": "other", "seconds": 8.1}, {"box": [86, 1611, 338, 1817], "score": 0.302, "kind": "other", "raw": "other", "seconds": 3.1}], "heron_seconds": 3.249, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p029", "size": [1265, 1817], "areas": [{"box": [910, 8, 1224, 304], "score": 0.678, "kind": "other", "raw": "other", "seconds": 3.1}, {"box": [913, 410, 1120, 671], "score": 0.417, "kind": "other", "raw": "other", "seconds": 3.2}, {"box": [115, 512, 1121, 1035], "score": 0.818, "kind": "line", "raw": "line", "seconds": 10.0}, {"box": [116, 998, 1119, 1703], "score": 0.99, "kind": "other", "raw": "other", "seconds": 13.7}], "heron_seconds": 0.157, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p030", "size": [1265, 1817], "areas": [{"box": [277, 423, 641, 747], "score": 0.795, "kind": "other", "raw": "other", "seconds": 3.2}, {"box": [144, 811, 427, 1072], "score": 0.772, "kind": "other", "raw": "other", "seconds": 3.2}, {"box": [142, 910, 1150, 1441], "score": 0.397, "kind": "line", "raw": "line", "seconds": 10.2}], "heron_seconds": 0.116, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p038", "size": [1265, 1817], "areas": [{"box": [112, 351, 469, 674], "score": 0.463, "kind": "other", "raw": "other", "seconds": 3.2}, {"box": [133, 766, 478, 1095], "score": 0.368, "kind": "other", "raw": "other", "seconds": 3.2}, {"box": [136, 1161, 508, 1695], "score": 0.476, "kind": "other", "raw": "other", "seconds": 4.6}], "heron_seconds": 0.113, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p040", "size": [1265, 1817], "areas": [{"box": [198, 460, 616, 941], "score": 0.548, "kind": "other", "raw": "other", "seconds": 6.4}, {"box": [451, 1134, 1179, 1635], "score": 0.912, "kind": "bar", "raw": "bar", "seconds": 8.1}], "heron_seconds": 0.093, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p042", "size": [1265, 1817], "areas": [{"box": [0, 251, 486, 841], "score": 0.94, "kind": "other", "raw": "other", "seconds": 6.4}, {"box": [448, 386, 1178, 909], "score": 0.957, "kind": "line", "raw": "line", "seconds": 8.2}, {"box": [138, 951, 468, 1372], "score": 0.384, "kind": "other", "raw": "other", "seconds": 4.6}], "heron_seconds": 0.093, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p043", "size": [1265, 1817], "areas": [{"box": [908, 8, 1225, 304], "score": 0.683, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [644, 272, 1169, 829], "score": 0.695, "kind": "other", "raw": "other", "seconds": 6.5}, {"box": [85, 515, 813, 1052], "score": 0.68, "kind": "line", "raw": "line", "seconds": 8.2}, {"box": [908, 935, 1028, 1143], "score": 0.745, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [936, 1285, 1058, 1492], "score": 0.789, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [873, 1465, 1000, 1668], "score": 0.824, "kind": "other", "raw": "other", "seconds": 3.3}], "heron_seconds": 0.094, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p066", "size": [1265, 1817], "areas": [{"box": [166, 753, 1160, 1344], "score": 0.353, "kind": "other", "raw": "other", "seconds": 10.4}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p070", "size": [1265, 1817], "areas": [{"box": [145, 253, 1178, 920], "score": 0.985, "kind": "bar", "raw": "bar", "seconds": 14.0}], "heron_seconds": 0.102, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p072", "size": [1265, 1817], "areas": [{"box": [134, 533, 1264, 1209], "score": 0.796, "kind": "line", "raw": "line", "seconds": 14.1}], "heron_seconds": 0.097, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p093", "size": [1265, 1817], "areas": [{"box": [903, 9, 1220, 308], "score": 0.448, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [276, 412, 960, 1173], "score": 0.964, "kind": "other", "raw": "other", "seconds": 11.6}], "heron_seconds": 0.092, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p095", "size": [1265, 1817], "areas": [{"box": [909, 0, 1227, 305], "score": 0.395, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [889, 261, 1125, 606], "score": 0.795, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [88, 499, 1107, 1035], "score": 0.752, "kind": "bar", "raw": "bar", "seconds": 10.4}, {"box": [775, 1177, 1237, 1676], "score": 0.439, "kind": "other", "raw": "other", "seconds": 6.5}, {"box": [86, 1216, 815, 1537], "score": 0.44, "kind": "other", "raw": "other", "seconds": 5.8}], "heron_seconds": 0.09, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p096", "size": [1265, 1817], "areas": [{"box": [36, 506, 486, 985], "score": 0.966, "kind": "bar", "raw": "bar", "seconds": 6.5}, {"box": [141, 1008, 1179, 1501], "score": 0.961, "kind": "other", "raw": "other", "seconds": 10.3}], "heron_seconds": 0.092, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p098", "size": [1265, 1817], "areas": [{"box": [145, 776, 464, 1663], "score": 0.936, "kind": "other", "raw": "other", "seconds": 5.8}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p101", "size": [1265, 1817], "areas": [{"box": [910, 9, 1221, 304], "score": 0.559, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [771, 254, 1135, 650], "score": 0.97, "kind": "other", "raw": "other", "seconds": 4.7}, {"box": [534, 1093, 1121, 1668], "score": 0.955, "kind": "other", "raw": "other", "seconds": 6.5}], "heron_seconds": 0.092, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p102", "size": [1265, 1817], "areas": [{"box": [637, 332, 1177, 799], "score": 0.686, "kind": "bar", "raw": "bar", "seconds": 6.5}, {"box": [144, 333, 683, 800], "score": 0.719, "kind": "bar", "raw": "bar", "seconds": 6.5}, {"box": [469, 1213, 1189, 1699], "score": 0.975, "kind": "other", "raw": "other", "seconds": 8.2}], "heron_seconds": 0.09, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p104", "size": [1265, 1817], "areas": [], "heron_seconds": 0.093, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p133", "size": [1265, 1817], "areas": [{"box": [0, 0, 1265, 1817], "score": 0.362, "kind": "other", "raw": "other", "seconds": 26.6}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p135", "size": [1265, 1817], "areas": [{"box": [910, 0, 1243, 305], "score": 0.314, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [85, 252, 1120, 793], "score": 0.959, "kind": "line", "raw": "line", "seconds": 10.4}, {"box": [425, 1126, 1148, 1599], "score": 0.987, "kind": "other", "raw": "other", "seconds": 8.3}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p137", "size": [1265, 1817], "areas": [{"box": [909, 8, 1196, 305], "score": 0.689, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [85, 699, 1119, 1261], "score": 0.775, "kind": "line", "raw": "line", "seconds": 10.5}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p153", "size": [1265, 1817], "areas": [{"box": [909, 0, 1232, 306], "score": 0.377, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [86, 250, 1120, 832], "score": 0.829, "kind": "bar", "raw": "bar", "seconds": 10.4}, {"box": [773, 1191, 1232, 1601], "score": 0.513, "kind": "other", "raw": "other", "seconds": 6.4}], "heron_seconds": 0.092, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p155", "size": [1265, 1817], "areas": [{"box": [909, 0, 1231, 305], "score": 0.419, "kind": "other", "raw": "other", "seconds": 3.3}, {"box": [734, 229, 1151, 711], "score": 0.846, "kind": "other", "raw": "other", "seconds": 6.5}, {"box": [86, 576, 972, 1146], "score": 0.577, "kind": "other", "raw": "other", "seconds": 8.3}, {"box": [684, 1310, 1186, 1707], "score": 0.952, "kind": "other", "raw": "other", "seconds": 6.5}], "heron_seconds": 0.092, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "wm2023-p192", "size": [1265, 1817], "areas": [{"box": [684, 253, 1080, 608], "score": 0.899, "kind": "other", "raw": "other", "seconds": 4.3}, {"box": [205, 265, 610, 613], "score": 0.9, "kind": "other", "raw": "other", "seconds": 4.4}, {"box": [146, 841, 661, 1318], "score": 0.91, "kind": "other", "raw": "other", "seconds": 6.5}, {"box": [635, 857, 1119, 1301], "score": 0.945, "kind": "other", "raw": "other", "seconds": 6.5}], "heron_seconds": 0.093, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p042", "size": [1275, 1651], "areas": [{"box": [602, 1036, 1148, 1530], "score": 0.801, "kind": "bar", "raw": "bar", "seconds": 6.5}, {"box": [121, 1041, 633, 1527], "score": 0.832, "kind": "bar", "raw": "bar", "seconds": 6.5}], "heron_seconds": 0.09, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p045", "size": [1275, 1651], "areas": [{"box": [120, 87, 1150, 574], "score": 0.585, "kind": "other", "raw": "other", "seconds": 10.4}, {"box": [125, 575, 1140, 1041], "score": 0.945, "kind": "line", "raw": "line", "seconds": 10.5}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p049", "size": [1275, 1651], "areas": [{"box": [129, 85, 1144, 617], "score": 0.978, "kind": "bar", "raw": "bar", "seconds": 10.5}], "heron_seconds": 0.089, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p051", "size": [1275, 1651], "areas": [{"box": [123, 749, 1150, 1253], "score": 0.98, "kind": "line", "raw": "line", "seconds": 10.5}], "heron_seconds": 0.092, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p054", "size": [1275, 1651], "areas": [{"box": [130, 890, 1144, 1433], "score": 0.753, "kind": "bar", "raw": "bar", "seconds": 10.5}], "heron_seconds": 0.089, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p059", "size": [1275, 1651], "areas": [{"box": [121, 260, 1135, 737], "score": 0.987, "kind": "line", "raw": "line", "seconds": 10.4}, {"box": [121, 988, 1134, 1422], "score": 0.983, "kind": "bar", "raw": "bar", "seconds": 10.4}], "heron_seconds": 0.092, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p061", "size": [1275, 1651], "areas": [{"box": [122, 646, 1149, 1157], "score": 0.974, "kind": "bar", "raw": "bar", "seconds": 10.4}], "heron_seconds": 0.09, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p064", "size": [1275, 1651], "areas": [{"box": [132, 1010, 1150, 1503], "score": 0.973, "kind": "other", "raw": "other", "seconds": 10.5}], "heron_seconds": 0.09, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p065", "size": [1275, 1651], "areas": [{"box": [122, 624, 1147, 1173], "score": 0.986, "kind": "bar", "raw": "bar", "seconds": 10.5}], "heron_seconds": 0.09, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p068", "size": [1241, 1754], "areas": [{"box": [124, 353, 1117, 793], "score": 0.979, "kind": "bar", "raw": "bar", "seconds": 10.5}, {"box": [124, 1182, 1142, 1569], "score": 0.984, "kind": "bar", "raw": "bar", "seconds": 10.5}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p078", "size": [1241, 1754], "areas": [{"box": [108, 170, 1132, 1552], "score": 0.977, "kind": "bar", "raw": "bar", "seconds": 22.5}], "heron_seconds": 0.092, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p080", "size": [1241, 1754], "areas": [{"box": [124, 962, 1115, 1575], "score": 0.973, "kind": "bar", "raw": "bar", "seconds": 10.4}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p081", "size": [1241, 1754], "areas": [{"box": [126, 435, 1108, 1052], "score": 0.87, "kind": "other", "raw": "other", "seconds": 10.4}], "heron_seconds": 0.093, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p086", "size": [1241, 1754], "areas": [{"box": [121, 664, 1102, 1550], "score": 0.791, "kind": "bar", "raw": "bar", "seconds": 14.3}], "heron_seconds": 0.091, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
{"page": "youth2022-p089", "size": [1241, 1754], "areas": [{"box": [114, 113, 1088, 784], "score": 0.952, "kind": "bar", "raw": "bar", "seconds": 14.3}], "heron_seconds": 0.093, "gpu": "Tesla T4 + Tesla T4", "patram": "02bef1fe7f87ee19288aacca852a7314567e3d96", "heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8", "prompt": "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other.", "settings": [0.3, 0.6, 0.05, 0.8, 0.02, 0.04]}
'''

# ---------- Run ----------
PROJECT, OUT, INPUTS = Path("/kaggle/temp/chhoo_project"), Path("/kaggle/working/chhoo_results"), Path("/kaggle/input")
for name, text in FILES.items():
    (PROJECT / name).parent.mkdir(parents=True, exist_ok=True)
    (PROJECT / name).write_text(text, encoding="utf-8")
for name in [name for name in sys.modules if name.split(".")[0] == "chhoo"]:
    del sys.modules[name]  # a second run must use the files above
sys.path.insert(0, str(PROJECT))
for name in ("model", "heron", "processor"):
    globals().pop(name, None)  # an older cell may still hold the GPU memory
gc.collect()
torch.cuda.empty_cache()

from kaggle_secrets import UserSecretsClient
from chhoo import gpu_run, results
from chhoo.ocr import load_ocr

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "graph_areas.jsonl").write_text(FILES["data/observed/graph_areas_2026-12-27.jsonl"], encoding="utf-8")
plan = json.loads(FILES["data/graph_test_pages.json"])
older = gpu_run.copy_older_results(INPUTS, OUT) + gpu_run.copy_older_results(OUT.parent, OUT)
print("Used again from an earlier run:", ", ".join(older) or "nothing")
pdfs = {name: gpu_run.get_pdf(name, document, Path("/kaggle/temp"), INPUTS) for name, document in plan["documents"].items()}
try:
    gpu_run.run(OUT, plan, pdfs, UserSecretsClient().get_secret("HF_TOKEN"), gpu_run.real_models(), load_ocr())
    print("\nEverything is done.")
except gpu_run.Stopped as stopped:
    print(f"\n{stopped}")
finally:
    shutil.make_archive("/kaggle/working/chhoo_results", "zip", OUT)
    print("\n" + results.kaggle_summary(OUT))
    print("\nNow download chhoo_results.zip from the Output panel.")
