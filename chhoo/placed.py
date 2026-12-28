"""Printed numbers matched by place and colour, for graphs where the bars or points cannot be measured.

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
