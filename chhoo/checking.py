"""The main check: measure the pixels, then compare with Patram. Any doubt hides the number."""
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
