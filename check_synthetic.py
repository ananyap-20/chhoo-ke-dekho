"""Test the checks on SYNTHETIC graphs: python check_synthetic.py [number of random graphs] [seed]

No Patram here. The answers are MOCK, and many of them are wrong on purpose.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

from chhoo.axis import CannotMeasure
from chhoo.checking import Key, Measured, compare, measure_graph
from chhoo.ocr import ReadText, load_ocr
from chhoo.parsing import WholeReading, parse_whole
from chhoo.printed import read_printed
from chhoo.schema import Axis
from chhoo.summary import TOLERANCE_FRACTION
from chhoo.synthetic import SPECS, Ink, Spec, Style, draw_graph, truth_of

ANSWERS = Path("data/mock/answers.json")
PALETTES = (("#4477aa", "#ddaa33"), ("#1b9e77", "#d95f02"), ("#cc3311", "#0077bb"), ("#7030a0", "#92d050"))
AXES = ((0, 10, 20, 30, 40, 50), (0, 20, 40, 60, 80, 100), (0, 5, 10, 15, 20), (0, 100, 200, 300, 400), (40, 50, 60, 70, 80))
NAMES = (("2015", "2016", "2017", "2018", "2019", "2020"), ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat"),
         ("Delhi", "Goa", "Kerala", "Assam", "Bihar", "Punjab"))


def random_spec(rng: random.Random, number: int) -> Spec:
    ticks, names = rng.choice(AXES), rng.choice(NAMES)[:rng.randint(3, 6)]
    size, series = ticks[-1] - ticks[0], ("Boys", "Girls")[:rng.randint(1, 2)]
    values = {s: tuple(round(ticks[0] + size * rng.uniform(0.08, 0.93), 1) for _ in names) for s in series}
    kind = "line" if number % 3 == 2 else "bar"
    kinds = [k for k, chance in (("labelled", 0.4), ("blurred", 0.25)) if rng.random() < chance]
    ink = None
    if number % 2:
        s, c = rng.choice(series), rng.choice(names)
        true = values[s][names.index(c)]
        ink = Ink(s, c, true - size * rng.uniform(0.03, 0.4), true + size * rng.uniform(0.03, 0.4),
                  rng.choice(("ellipse", "rectangle")), rng.random() < 0.5)
    style = Style(rng.choice(PALETTES), rng.random() < 0.5, rng.random() < 0.7, rng.choice((9, 10, 12)),
                  rng.choice(((6.4, 4.4), (5, 3.5), (7, 3.6))), rng.choice(("white", "#fdf3e0", "#e8f1fa")))
    return Spec(kind, "Random graph", "Group", "Amount", "", ticks, names, values, tuple(kinds), ink,
                rng.choice((0, 0, 0, 1.5, -2.5)), style)


def wrong_answers(spec: Spec, rng: random.Random) -> dict[Key, list[float]]:
    """For every value: small and large mistakes. For a covered value also the edges of the ink."""
    size = spec.ticks[-1] - spec.ticks[0]
    wrong = {key: [value + size * sign * part for sign in (1, -1) for part in (0.021, 0.04, rng.uniform(0.05, 0.4))]
             for key, value in truth_of(spec).items()}
    if spec.ink:
        key = (spec.ink.series, spec.ink.category)
        wrong = {**wrong, key: [*wrong[key], spec.ink.low, spec.ink.high]}
    return wrong


def measure(spec: Spec, whole: WholeReading, read_text: ReadText) -> tuple[dict[Key, Measured], float]:
    try:
        return measure_graph(draw_graph(spec), whole, read_text)
    except CannotMeasure as error:
        return {key: Measured(None, reason=str(error)) for key in truth_of(spec)}, 1.0


def count_random(total: int, seed: int, read_text: ReadText) -> tuple[Counter, Counter]:
    rng, counts, reasons = random.Random(seed), Counter(), Counter()
    for number in range(total):
        spec = random_spec(rng, number)
        truth, size = truth_of(spec), spec.ticks[-1] - spec.ticks[0]
        whole = WholeReading(spec.graph_type, "", Axis(), Axis("", "", spec.ticks), tuple(spec.values),
                             spec.categories, truth)
        measured, _ = measure(spec, whole, read_text)
        covered = (spec.ink.series, spec.ink.category) if spec.ink else None
        wrong = wrong_answers(spec, rng)
        for key, true in truth.items():
            group = "covered" if key == covered else spec.graph_type
            value = compare(*key, true, measured[key], size)
            counts[f"{group}: correct answer {'shown' if value.status == 'accepted' else 'hidden'}"] += 1
            if value.status != "accepted" and key != covered:
                reasons[f"{spec.graph_type}: {value.reason}"] += 1
            for answer in wrong[key]:
                if abs(answer - true) <= TOLERANCE_FRACTION * size:
                    continue  # an ink edge right at the true value is not a wrong answer
                shown = compare(*key, answer, measured[key], size).status == "accepted"
                counts[f"{group}: wrong answer {'SHOWN' if shown else 'hidden'}"] += 1
    return counts, reasons


def printed_spec(rng: random.Random, number: int) -> Spec:
    """A graph with printed numbers and no value axis."""
    spec = random_spec(rng, number)
    kinds = tuple(dict.fromkeys(("labelled", *spec.kinds)))
    names = NAMES[number % len(NAMES)][:max(4, len(spec.categories))]
    size = spec.ticks[-1] - spec.ticks[0]
    values = {s: tuple(round(spec.ticks[0] + size * rng.uniform(0.08, 0.9), 1) for _ in names) for s in spec.values}
    ink = None if spec.ink is None else replace(spec.ink, category=rng.choice(names))
    return replace(spec, kinds=kinds, categories=names, values=values, ink=ink, style=replace(spec.style, value_axis=False))


def _moved_labels(spec: Spec, rng: random.Random) -> dict[str, tuple[float, ...]]:
    """What a graph would say if two of its printed numbers were swapped."""
    name = rng.choice(list(spec.values))
    row = list(spec.values[name])
    a, b = rng.sample(range(len(row)), 2)
    row[a], row[b] = row[b], row[a]
    return {**spec.values, name: tuple(row)}


def count_printed(total: int, seed: int, read_text: ReadText) -> tuple[Counter, Counter]:
    """Printed numbers. Wrong answers are the numbers of every other bar. In a third of the graphs two printed
    numbers stand at the wrong bars, and the pretend reader agrees with them."""
    rng, counts = random.Random(seed), Counter()
    for number in range(total):
        spec = printed_spec(rng, number)
        labels = _moved_labels(spec, rng) if number % 3 == 0 else None
        truth, size = truth_of(spec), spec.ticks[-1] - spec.ticks[0]
        whole = WholeReading(spec.graph_type, "", Axis(), Axis(), tuple(spec.values), spec.categories, truth)
        try:
            found = read_printed(draw_graph(spec, labels), whole, read_text)
        except CannotMeasure:
            found = {}
        for key, true in truth.items():
            on_paper = true if labels is None else labels[key[0]][spec.categories.index(key[1])]
            counts[f"printed number at the right bar {'shown' if found.get(key) == true else 'hidden'}"] += on_paper == true
            counts["wrong answers tried"] += sum(other != true for other in truth.values())
            if key in found and found[key] != true:
                far = abs(found[key] - true) > TOLERANCE_FRACTION * size
                counts["wrong number SHOWN" if far else "wrong number SHOWN, less than 2% of the axis off"] += 1
    return counts, Counter()


def count_fixed(read_text: ReadText) -> tuple[Counter, Counter]:
    """The 19 fixed graphs with the saved MOCK answers. Graph 18 has the real mistakes Patram made on 26 Dec."""
    answers, counts = json.loads(ANSWERS.read_text(encoding="utf-8"))["graphs"], Counter()
    reasons = Counter()
    for number, spec in enumerate(SPECS, start=1):
        whole, truth = parse_whole(answers[f"synthetic-p{number:03d}-g1"]["whole"]), truth_of(spec)
        measured, size = measure(spec, whole, read_text)
        for key, true in truth.items():
            answer, value = whole.values[key], compare(*key, whole.values[key], measured[key], size)
            shown = value.status == "accepted"
            right = answer is not None and abs(answer - true) <= TOLERANCE_FRACTION * size
            counts[("correct" if right else "wrong or unclear") + (" SHOWN" if shown else " hidden")] += 1
            if right and not shown:
                reasons[f"graph {number}: {value.reason}"] += 1
            if spec.ink and key == (spec.ink.series, spec.ink.category):
                counts["covered bars" + (" SHOWN" if shown else " hidden")] += 1
    return counts, reasons


def show(title: str, counts: Counter, reasons: Counter) -> None:
    print(f"{title}:", *(f"  {name}: {n}" for name, n in sorted(counts.items())), sep="\n")
    print("  Why correct answers were hidden:", *(f"    {n} x {why}" for why, n in reasons.most_common()), "", sep="\n")


def main() -> None:
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    read_text = load_ocr()
    print("SYNTHETIC graphs and MOCK answers. This is not Patram's accuracy.")
    print("Correct means within 2% of the axis range.\n")
    show("19 fixed graphs", *count_fixed(read_text))
    show(f"{total} random graphs, seed {seed}", *count_random(total, seed, read_text))
    show(f"{total} random graphs with printed numbers and no value axis, seed {seed}", *count_printed(total, seed, read_text))


if __name__ == "__main__":
    main()
