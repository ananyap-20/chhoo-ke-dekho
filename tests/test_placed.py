"""Printed numbers matched by place and colour. Every attack must show nothing wrong. The graphs are drawn here."""
import io
from dataclasses import replace

import pytest
from matplotlib.figure import Figure
from PIL import Image

from chhoo.checking import check_graph
from chhoo.ocr import load_ocr
from chhoo.parsing import WholeReading
from chhoo.placed import place_numbers
from chhoo.schema import Axis

NAMES = ("1971", "1981", "1991", "2001", "2011")
MEN, WOMEN = (45.9, 53.5, 64.1, 75.3, 80.9), (22.3, 28.5, 39.2, 53.7, 64.8)


@pytest.fixture(scope="module")
def read_text():
    return load_ocr()


def draw(lines, turned_names=False):
    """A line graph like the ones in the reports: no value axis, numbers printed at the points."""
    figure = Figure(figsize=(7, 4), dpi=150, layout="constrained")
    ax = figure.subplots()
    for name, values, colour in lines:
        ax.plot(range(5), values, marker="o", markersize=9, color=colour, label=name, linewidth=2)
        for x, value in enumerate(values):
            ax.annotate(f"{value}", (x, value), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=11)
    ax.set(yticks=[], ylim=(0, 100), xlim=(-0.6, 4.6))
    ax.set_xticks(range(5), NAMES, rotation=90 if turned_names else 0)
    if len(lines) > 1:
        ax.legend(loc="lower right", ncols=2)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return Image.open(buffer).convert("RGB")


def reading(**series):
    values = {(name, c): v for name, row in series.items() for c, v in zip(NAMES, row)}
    return WholeReading("line", "", Axis(), Axis(), tuple(series), NAMES, values)


def test_numbers_of_one_line_are_found_with_and_without_readable_names(read_text):
    whole = reading(Men=MEN)
    for turned in (False, True):
        image = draw([("Men", MEN, "#2e7d32")], turned)
        assert len(place_numbers(image, whole, read_text)) >= 4
    values = check_graph(image, whole, read_text)
    assert {v.status for v in values if v.is_shown} == {"printed"}


def test_two_lines_need_the_right_colour(read_text):
    image = draw([("Men", MEN, "#2e7d32"), ("Women", WOMEN, "#1565c0")])
    assert len(place_numbers(image, reading(Men=MEN, Women=WOMEN), read_text)) >= 8
    assert not place_numbers(image, reading(Men=WOMEN, Women=MEN), read_text)


def test_wrong_answers_are_never_placed(read_text):
    for turned in (False, True):
        image = draw([("Men", MEN, "#2e7d32")], turned)
        swapped = (MEN[1], MEN[0], *MEN[2:])
        attacks = [MEN[1:] + MEN[:1], MEN[::-1], swapped, tuple(v + 1 for v in MEN), (45.8, *MEN[1:])]
        for attack in attacks:
            wrong = {("Men", c) for c, true, answer in zip(NAMES, MEN, attack) if true != answer}
            assert not wrong & place_numbers(image, reading(Men=attack), read_text)


def test_a_list_shifted_by_one_is_refused_without_names(read_text):
    image = draw([("Men", MEN, "#2e7d32")], turned_names=True)
    short = reading(Men=MEN)
    short = replace(short, categories=NAMES[:4], values={("Men", c): v for c, v in zip(NAMES[:4], MEN[1:])})
    assert not place_numbers(image, short, read_text)


def test_a_number_seen_on_the_graph_is_shown_only_with_a_warning(monkeypatch):
    from chhoo import checking
    from chhoo.axis import CannotMeasure
    from chhoo.ocr import Text
    whole = WholeReading("bar", "T", Axis(), Axis(ticks=(0, 50)), ("S",), ("A", "B", "C"), {("S", "A"): 50.0, ("S", "B"): 31.0, ("S", "C"): 47.0})

    def cannot(*_):
        raise CannotMeasure("no axis")
    monkeypatch.setattr(checking, "measure_graph", cannot)
    texts = [Text(word, 10.0 * i, 0.0, 10.0 * i + 8, 8.0) for i, word in enumerate(("0", "50", "31", "74"), start=1)]
    monkeypatch.setattr("chhoo.placed.read_twice", lambda *_: texts)
    monkeypatch.setattr(checking, "_printed_numbers", lambda *_: {})
    got = [(v.status, v.value) for v in checking.check_graph(Image.new("RGB", (100, 50), "white"), whole, lambda _: texts)]
    assert got == [("not_reliable", None), ("found", 31), ("not_reliable", None)]  # 50 stands only at the axis, 47 is nowhere
