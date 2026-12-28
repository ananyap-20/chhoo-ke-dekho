"""Pixel measurement on SYNTHETIC graphs with known values. OCR is real."""
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from chhoo.checking import check_graph, measure_graph
from chhoo.parsing import WholeReading
from chhoo.schema import Axis
from chhoo.synthetic import LITERACY, LITERACY_INK, SPECS, Ink, Style, draw_graph

HIDDEN_BAR = ("Girls", "2001")


def answers(spec, **changes):
    """A perfect answer sheet, with chosen values changed."""
    values = {(s, c): v for s, row in spec.values.items() for c, v in zip(spec.categories, row)}
    return WholeReading(spec.graph_type, spec.title, Axis(spec.x_label), Axis(spec.y_label, spec.unit, spec.ticks),
                        tuple(spec.values), spec.categories, {**values, **changes.get("values", {})})


def shown(spec, read_text, values=None, **changes):
    whole = replace(answers(spec, values=values or {}), **changes)
    return {(v.series, v.category): v.value for v in check_graph(draw_graph(spec), whole, read_text)
            if v.status == "accepted"}


def named(*kinds):
    return next(s for s in SPECS if set(kinds) <= set(s.kinds))


@pytest.mark.parametrize("spec", [s for s in SPECS if not s.ink], ids=lambda s: f"{s.title}-{'-'.join(s.kinds)}")
def test_correct_answers_on_undamaged_graphs_are_shown(spec, read_text):
    truth = answers(spec).values
    got = shown(spec, read_text)
    assert all(truth[key] == value for key, value in got.items())
    if spec.graph_type == "bar":
        assert got == truth


@pytest.mark.parametrize("answer", [30, 58, 46])
@pytest.mark.parametrize("same_colour", [False, True])
@pytest.mark.parametrize("shape", ["ellipse", "rectangle"])
@pytest.mark.parametrize("damage", [{}, {"tilt": 2, "kinds": ("blurred",)}], ids=["clean", "tilted-blurred"])
def test_the_ink_hidden_bar_is_never_shown(answer, same_colour, shape, damage, read_text):
    ink = replace(LITERACY_INK, same_colour_as_bar=same_colour, shape=shape)
    got = shown(replace(LITERACY, ink=ink, **damage), read_text, {HIDDEN_BAR: answer})
    assert HIDDEN_BAR not in got


def test_other_bars_on_the_inked_graph_are_still_shown(read_text):
    got = shown(replace(LITERACY, ink=LITERACY_INK), read_text)
    assert len(got) >= 6


@pytest.mark.parametrize("low, high", [(44, 52), (10, 47), (45, 90)])
def test_ink_that_touches_the_top_hides_the_bar(low, high, read_text):
    for same_colour in (True, False):
        ink = Ink(*HIDDEN_BAR, low, high, same_colour_as_bar=same_colour)
        assert HIDDEN_BAR not in shown(replace(LITERACY, ink=ink), read_text, {HIDDEN_BAR: high})


def test_a_wrong_answer_beyond_two_percent_of_the_axis_is_hidden(read_text):
    wrong = {("Boys", "1981"): 45, ("Girls", "2011"): 64, ("Boys", "2011"): 58}
    got = shown(LITERACY, read_text, wrong)
    assert set(got) == set(answers(LITERACY).values) - set(wrong)


def test_swapped_series_or_shifted_categories_are_hidden(read_text):
    truth = answers(LITERACY).values
    swapped = {(s, c): truth[({"Boys": "Girls", "Girls": "Boys"}[s], c)] for s, c in truth}
    assert shown(LITERACY, read_text, swapped) == {}


@pytest.mark.parametrize("ticks", [(), tuple(range(0, 181, 20)), tuple(range(0, 91, 30))])
def test_everything_is_hidden_when_ocr_and_patram_read_the_axis_differently(ticks, read_text):
    assert shown(LITERACY, read_text, y_axis=Axis("Literacy rate", "%", ticks)) == {}


def test_everything_is_hidden_when_the_axis_is_uneven(read_text):
    def one_wrong_number(image):
        return [replace(t, text="75") if t.text == "70" else t for t in read_text(image)]
    ticks = tuple(75 if t == 70 else t for t in LITERACY.ticks)
    assert shown(LITERACY, one_wrong_number, y_axis=Axis("", "", ticks)) == {}


def test_a_name_that_is_not_on_the_graph_hides_its_values(read_text):
    names = ("1981", "1991", "2001", "2021")
    whole = answers(LITERACY)
    values = {(s, {"2011": "2021"}.get(c, c)): v for (s, c), v in whole.values.items()}
    checked = check_graph(draw_graph(LITERACY), replace(whole, categories=names, values=values), read_text)
    got = {(v.series, v.category) for v in checked if v.status == "accepted"}
    assert not any(category == "2021" for _, category in got)


def test_line_points_covered_by_ink_are_never_shown(read_text):
    spec = named("double-line")
    for same_colour in (True, False):
        for shape in ("ellipse", "rectangle"):
            ink = Ink("Team A", "15", 100, 140, shape=shape, same_colour_as_bar=same_colour)
            for answer in (100, 120, 140):
                got = shown(replace(spec, ink=ink), read_text, {("Team A", "15"): answer})
                assert ("Team A", "15") not in got


def test_every_hidden_value_has_a_reason_and_no_number(read_text):
    values = check_graph(draw_graph(replace(LITERACY, ink=LITERACY_INK)), answers(LITERACY), read_text)
    assert all(v.value is None and v.reason for v in values if v.status == "not_reliable")


@pytest.mark.parametrize("style", [Style(outline=False, background="#e8f1fa"), Style(), Style(outline=False)])
@pytest.mark.parametrize("kinds", [("double-bar",), ("double-bar", "blurred")])
def test_a_bar_top_under_the_legend_is_never_measured_as_the_legend_edge(style, kinds, read_text):
    spec = replace(LITERACY, values={**LITERACY.values, "Boys": (82, 58, 71, 77)}, style=style, kinds=kinds)
    measured, size = measure_graph(draw_graph(spec), answers(spec), read_text)
    first = measured[("Boys", "1981")].value
    assert first is None or abs(first - 82) < 0.02 * size


def test_a_light_patch_over_a_bar_top_hides_the_bar(read_text):
    for style in (Style(), Style(outline=False, background="#e8f1fa")):
        image = draw_graph(replace(LITERACY, style=style))
        clean, _ = measure_graph(image, answers(LITERACY), read_text)
        assert clean[HIDDEN_BAR].value is not None
        pixels = np.array(image)
        column = np.nonzero((np.abs(pixels[400].astype(int) - (221, 170, 51)) < 12).all(axis=1))[0]
        middle = column[(column > 0.55 * image.width) & (column < 0.75 * image.width)]
        pixels[200:380, middle.min() - 8:middle.max() + 9] = 255
        covered, _ = measure_graph(Image.fromarray(pixels), answers(LITERACY), read_text)
        assert covered[HIDDEN_BAR].value is None
