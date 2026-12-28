"""Graphs built to push a wrong number through. SYNTHETIC values, pretend answers."""
import io

import pytest
from matplotlib.figure import Figure
from PIL import Image

from chhoo import checking
from chhoo.checking import check_graph
from chhoo.parsing import WholeReading
from chhoo.schema import Axis

DAYS = ("Mon", "Tue", "Wed", "Thu")


def picture(draw, ticks, size=(6.4, 4.4), names=DAYS, quality=None):
    figure = Figure(figsize=size, dpi=150, layout="constrained")
    ax = figure.subplots()
    draw(ax)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])
    saved = io.BytesIO()
    figure.savefig(saved, format="png")
    image = Image.open(saved).convert("RGB")
    if quality:
        small = io.BytesIO()
        image.save(small, "JPEG", quality=quality)
        image = Image.open(small).convert("RGB")
    return image


def accepted(image, kind, ticks, answers, read_text, names=DAYS):
    values = {(s, c): v for s, row in answers.items() for c, v in zip(names, row)}
    whole = WholeReading(kind, "", Axis(), Axis("", "", tuple(ticks)), tuple(answers), names, values)
    return {(v.series, v.category): v.value for v in check_graph(image, whole, read_text) if v.status == "accepted"}


def bars(rows, width=0.4, **options):
    def draw(ax):
        for i, (name, row) in enumerate(rows.items()):
            ax.bar([x + i * width for x in range(len(row))], row, width, label=name, **options)
        if len(rows) > 1:
            ax.legend()
    return draw


@pytest.mark.parametrize("ticks, rows, name", [
    ((-10, -5, 0, 5, 10), {"A": (5, -10, 6, 8)}, "A"),
    ((-40, -30, -20, -10, 0), {"A": (-12, -40, -25, -31)}, "A"),
    ((-50, -25, 0, 25, 50), {"Profit": (30, -50, 40, 20), "Loss": (10, 20, 30, 40)}, "Profit"),
    ((-10, -5, 0, 5, 10), {"A": (5, -0.6, 6, 8)}, "A")])
def test_a_bar_below_zero_is_never_shown_as_zero(ticks, rows, name, read_text):
    pretend = {**rows, name: (rows[name][0], 0, *rows[name][2:])}
    assert (name, "Tue") not in accepted(picture(bars(rows), ticks), "bar", ticks, pretend, read_text)


@pytest.mark.parametrize("right_ticks", [(0, 500, 1000), (0, 250, 500, 750, 1000)])
def test_a_graph_with_two_value_axes_is_hidden(right_ticks, read_text):
    def draw(ax):
        other = ax.twinx()
        ax.plot(range(4), (12, 25, 18, 35), "o-", color="#4477aa", label="Rain")
        other.plot(range(4), (700, 800, 900, 750), "o-", color="#dd5522", label="Visitors")
        other.set_yticks(right_ticks)
        other.set_ylim(0, 1000)
        ax.legend(handles=[*ax.lines, *other.lines])
    ticks = tuple(range(0, 61, 10))
    pretend = {"Rain": (12, 25, 18, 35), "Visitors": (42, 48, 54, 45)}
    assert accepted(picture(draw, ticks), "line", ticks, pretend, read_text) == {}


@pytest.mark.parametrize("marker", ["^", "v", "s", "D"])
def test_other_marker_shapes_do_not_shift_the_value(marker, read_text):
    truth, ticks = (22, 45, 31, 58), tuple(range(0, 71, 10))
    image = picture(lambda ax: ax.plot(range(4), truth, marker=marker, ms=12, color="#4477aa"), ticks, (5, 3))
    for shift in (-3, -1.9, -1.5, 1.5, 1.9, 3):
        got = accepted(image, "line", ticks, {"A": tuple(v + shift for v in truth)}, read_text)
        assert all(abs(shift) <= 0.02 * 70 for _ in got)


def test_values_printed_at_the_bars_are_not_taken_for_a_second_axis(read_text):
    rows, ticks = {"A": (10, 20, 30, 40)}, (0, 10, 20, 30, 40, 50)

    def draw(ax):
        bars(rows)(ax)
        for value in (10, 20, 30):
            ax.text(3.35, value, str(value), va="center")
    assert len(accepted(picture(draw, ticks), "bar", ticks, rows, read_text)) == 4


@pytest.mark.parametrize("options, quality", [
    ({}, 35), ({"yerr": 6, "capsize": 8}, None), ({"hatch": "//"}, None), ({"edgecolor": "white", "linewidth": 3}, None)])
def test_noise_error_bars_and_patterns_never_show_a_wrong_number(options, quality, read_text):
    rows, ticks = {"Boys": (47, 58, 71, 77), "Girls": (23, 31, 46, 62)}, tuple(range(0, 91, 10))
    image = picture(bars(rows, **options), ticks, quality=quality)
    for shift in (-8, -6, -3, -2, 2, 3, 6, 8):
        pretend = {name: tuple(v + shift for v in row) for name, row in rows.items()}
        assert accepted(image, "bar", ticks, pretend, read_text) == {}


@pytest.mark.parametrize("colours", [("#4477aa", "#4488aa"), ("#4477aa", "#66aadd"), ("#888888", "#aaaaaa")])
def test_close_colours_never_swap_two_series(colours, read_text):
    rows, ticks = {"Boys": (47, 58, 71, 77), "Girls": (23, 31, 46, 62)}, tuple(range(0, 91, 10))

    def draw(ax):
        for i, (name, row) in enumerate(rows.items()):
            ax.bar([x + 0.4 * i for x in range(4)], row, 0.4, label=name, color=colours[i])
        ax.legend()
    swapped = {"Boys": rows["Girls"], "Girls": rows["Boys"]}
    assert accepted(picture(draw, ticks), "bar", ticks, swapped, read_text) == {}


def test_stacked_bars_never_show_the_total_as_the_upper_part(read_text):
    low, high, ticks = (2, 1, 3, 20), (40, 50, 30, 25), tuple(range(0, 91, 10))

    def draw(ax):
        ax.bar(range(4), low, 0.5, label="Boys", color="#4477aa")
        ax.bar(range(4), high, 0.5, bottom=low, label="Girls", color="#ddaa33")
        ax.legend()
    pretend = {"Boys": low, "Girls": tuple(a + b for a, b in zip(low, high))}
    got = accepted(picture(draw, ticks, (5, 3)), "bar", ticks, pretend, read_text)
    assert all(abs(value - high[DAYS.index(day)]) <= 1.8 for (name, day), value in got.items() if name == "Girls")


def test_an_unexpected_error_hides_one_graph_and_does_not_stop_the_book(monkeypatch, read_text):
    def broken(*_):
        raise ZeroDivisionError
    monkeypatch.setattr(checking, "measure_graph", broken)
    whole = WholeReading("bar", "", Axis(), Axis("", "", (0, 1)), ("A",), ("x",), {("A", "x"): 1.0})
    value = check_graph(Image.new("RGB", (9, 9)), whole, read_text)[0]
    assert value.status == "not_reliable" and "ZeroDivisionError" in value.reason
