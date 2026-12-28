"""Which colour belongs to which series, and where that colour is."""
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
