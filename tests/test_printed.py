"""Printed numbers: attacks first. SYNTHETIC graphs without a value axis, pretend answers, real OCR."""
import io
from dataclasses import replace

import pytest
from matplotlib.figure import Figure
from PIL import Image

from chhoo.axis import CannotMeasure, ValueAxis
from chhoo.checking import PRINTED, check_graph
from chhoo.ocr import Text
from chhoo.parsing import WholeReading
from chhoo.printed import Mark, fits_the_heights, match_labels
from chhoo.schema import Axis, Value

DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri")
ROWS = {"Boys": (47, 58, 71, 77, 64), "Girls": (23, 31, 46, 62, 55)}
COLOURS = ("#4477aa", "#ddaa33", "#cc3311")


def graph(rows, kind="bar", labels=None, axis=False, extra=None, size=(7, 4.4), below=False, shift=0.0):
    """Every number is printed at its bar or point, unless `labels` says something else."""
    figure = Figure(figsize=size, dpi=150, layout="constrained")
    ax = figure.subplots()
    width = 0.8 / len(rows)
    for i, (name, row) in enumerate(rows.items()):
        texts = (labels or rows)[name]
        if kind == "bar":
            xs = [x + (i - (len(rows) - 1) / 2) * width for x in range(len(row))]
            ax.bar(xs, row, width * 0.9, label=name, color=COLOURS[i])
        else:
            xs = list(range(len(row)))
            ax.plot(xs, row, "o-", ms=9, label=name, color=COLOURS[i])
        for x, value, text in zip(xs, row, texts):
            if text is not None:
                offset, side = ((0, -9), "top") if below else ((0, 9 if kind == "line" else 3), "bottom")
                ax.annotate(str(text), (x + shift, value), xytext=offset, textcoords="offset points", ha="center", va=side)
    if extra:
        extra(ax)
    ax.set_xticks(range(len(DAYS)), DAYS)
    ax.set_ylim(0, 100)
    if axis:
        ax.set_yticks(range(0, 101, 20))
    else:
        ax.set_yticks([])
    if len(rows) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3)
    saved = io.BytesIO()
    figure.savefig(saved, format="png")
    return Image.open(saved).convert("RGB")


def values(image, answers, read_text, kind="bar", ticks=()):
    table = {(s, c): v for s, row in answers.items() for c, v in zip(DAYS, row)}
    whole = WholeReading(kind, "", Axis(), Axis("", "", tuple(ticks)), tuple(answers), DAYS, table)
    return check_graph(image, whole, read_text)


def printed(*args, **options):
    return {(v.series, v.category): v.value for v in values(*args, **options) if v.status == "printed"}


def table(rows):
    return {(s, c): v for s, row in rows.items() for c, v in zip(DAYS, row)}


# ---------- attacks: a number from the wrong bar ----------

def test_numbers_moved_to_the_next_bar_are_never_shown(read_text):
    moved = {name: (*row[1:], row[0]) for name, row in ROWS.items()}
    assert printed(graph(ROWS), moved, read_text) == {}


def test_numbers_of_the_other_series_are_never_shown(read_text):
    assert printed(graph(ROWS), {"Boys": ROWS["Girls"], "Girls": ROWS["Boys"]}, read_text) == {}


def test_two_bars_with_swapped_printed_labels_are_not_shown_even_if_patram_agrees(read_text):
    wrong = {"A": (23, 71, 46, 58, 64)}  # Tue and Wed labels stand at the wrong bars
    got = printed(graph({"A": (23, 46, 71, 58, 64)}, labels=wrong), wrong, read_text)
    assert not {("A", "Tue"), ("A", "Wed")} & set(got)


def test_all_labels_one_bar_off_are_refused_by_the_heights(read_text):
    wrong = {"A": (64, 23, 46, 71, 38)}
    assert printed(graph({"A": (23, 46, 71, 38, 64)}, labels=wrong), wrong, read_text) == {}


@pytest.mark.parametrize("misread", [640, 6.4, 46, 84])
def test_a_misreading_shared_by_ocr_and_patram_is_refused_by_the_heights(misread, read_text):
    labels = {"A": (23, 46, 71, 38, misread)}
    assert ("A", "Fri") not in printed(graph({"A": (23, 46, 71, 38, 64)}, labels=labels), labels, read_text)


def test_a_missing_label_is_not_filled_with_the_neighbours_number(read_text):
    labels = {**ROWS, "Girls": (23, None, 46, 62, 55)}
    answers = {**ROWS, "Girls": (23, 58, 46, 62, 55)}
    got = printed(graph(ROWS, labels=labels), answers, read_text)
    assert ("Girls", "Tue") not in got and all(table(ROWS)[k] == v for k, v in got.items())


@pytest.mark.parametrize("shift", [0.2, -0.2, 0.4])
def test_labels_drawn_between_two_bars_never_give_a_wrong_number(shift, read_text):
    image = graph(ROWS, shift=shift)
    for answers in (ROWS, {"Boys": ROWS["Girls"], "Girls": ROWS["Boys"]}):
        assert all(table(ROWS)[key] == value for key, value in printed(image, answers, read_text).items())


def test_a_series_patram_did_not_mention_cannot_lend_its_numbers(read_text):
    image = graph({**ROWS, "Third": (90, 85, 20, 35, 10)})
    got = printed(image, {"Boys": (90, 85, 20, 35, 10), "Girls": ROWS["Girls"]}, read_text)
    assert all(name != "Boys" for name, _ in got)


def test_the_lines_of_two_series_never_swap_their_numbers(read_text):
    rows = {"Boys": (47, 58, 71, 77, 64), "Girls": (40, 50, 80, 70, 55)}
    for below in (False, True):
        image = graph(rows, "line", below=below)
        swapped = {"Boys": rows["Girls"], "Girls": rows["Boys"]}
        assert printed(image, swapped, read_text, kind="line") == {}
        assert all(table(rows)[k] == v for k, v in printed(image, rows, read_text, kind="line").items())


def test_the_total_above_stacked_bars_is_never_shown_as_a_part(read_text):
    low, high = (20, 25, 30, 20, 15), (40, 50, 30, 25, 35)
    total = tuple(a + b for a, b in zip(low, high))

    def draw(ax):
        ax.bar(range(5), high, 0.72, bottom=low, color=COLOURS[1], label="Girls")
        for x, t in enumerate(total):
            ax.annotate(str(t), (x, t), xytext=(0, 3), textcoords="offset points", ha="center")
    image = graph({"Boys": low}, labels={"Boys": (None,) * 5}, extra=draw)
    assert printed(image, {"Boys": total, "Girls": total}, read_text) == {}


def test_a_measurement_that_disagrees_wins_over_a_printed_number(read_text):
    drawn, labels = {"A": (23, 46, 71, 38, 64)}, {"A": (23, 46, 60, 38, 64)}
    got = {v.category: v for v in values(graph(drawn, labels=labels, axis=True), labels, read_text, ticks=range(0, 101, 20))}
    assert got["Wed"].status == "not_reliable" and got["Mon"].status == "accepted"


@pytest.mark.parametrize("answer", [48, 47.5, 470, None])
def test_patram_must_read_exactly_the_printed_number(answer, read_text):
    answers = {**ROWS, "Boys": (answer, *ROWS["Boys"][1:])}
    assert ("Boys", "Mon") not in printed(graph(ROWS), answers, read_text)


def test_an_unseen_point_with_a_printed_number_never_gives_a_wrong_number(read_text):
    """The heights cannot be used here. The place-and-colour rule may still show a number, but only a right one."""
    rows = {"Boys": (47, 58, 71, 77, 64), "Girls": (20, 30, 40, 50, 35)}

    def cover(ax):
        ax.plot([2], [71], "s", ms=26, color="black", zorder=9)
    picture = graph(rows, "line", extra=cover)
    assert all(rows[series][DAYS.index(day)] == value for (series, day), value in printed(picture, rows, read_text, kind="line").items())
    moved = {name: (*values[1:], values[0]) for name, values in rows.items()}
    assert printed(picture, moved, read_text, kind="line") == {}


def test_two_almost_equal_numbers_swapped_on_the_paper_are_never_shown(read_text):
    """The heights cannot tell 47 from 48. So neither number may be shown, even if the label is right."""
    rows = {"Boys": (47, 48, 71, 20, 90), "Girls": (10, 30, 59, 80, 38)}
    swapped = {**rows, "Boys": (48, 47, 71, 20, 90)}
    for labels in (rows, swapped):
        shown = printed(graph(rows, labels=labels), labels, read_text)
        assert ("Boys", DAYS[0]) not in shown and ("Boys", DAYS[1]) not in shown
        assert ("Boys", DAYS[4]) in shown


def test_a_number_that_lost_its_last_digit_is_not_used():
    marks = {("A", i): Mark(100 * i, 100 * i + 20, 200.0, 200.0) for i in range(4)}
    texts = [Text(t, 100 * i, 185, 100 * i + 20, 197) for i, t in enumerate(("29.", "105", "45.9", "71.3"))]
    assert match_labels(texts, marks, above_only=True) == {("A", 2): 45.9, ("A", 3): 71.3}


# ---------- correct numbers are shown ----------

FAR_APART = {"Boys": (45, 57, 71, 84, 64), "Girls": (20, 31, 38, 51, 77)}  # almost equal numbers are hidden on purpose


@pytest.mark.parametrize("kind, rows", [("bar", {"A": ROWS["Boys"]}), ("bar", FAR_APART), ("line", {"A": ROWS["Boys"]}),
                                        ("bar", {"A": (4.7, 58.2, 71.9, 77.0, 64.5)})])
def test_correct_printed_numbers_are_shown(kind, rows, read_text):
    got = printed(graph(rows, kind), rows, read_text, kind=kind)
    assert got.items() <= table(rows).items() and len(got) >= 0.8 * len(table(rows))


def test_a_printed_number_is_never_called_checked(read_text):
    shown = [v for v in values(graph(ROWS), ROWS, read_text) if v.status == "printed"]
    assert shown and {v.reason for v in shown} == {PRINTED}
    assert PRINTED == "printed on the graph, not measured" and "checked" not in PRINTED


# ---------- the two parts on their own ----------

def text(number, x, bottom, height=20):
    return Text(str(number), x - 15, bottom - height, x + 15, bottom)


def test_a_label_that_fits_two_bars_is_given_to_neither():
    marks = {("A", 0): Mark(100, 140, 200, 200), ("B", 0): Mark(110, 150, 200, 200)}
    assert match_labels([text(47, 125, 195)], marks, above_only=True) == {}


def test_two_labels_at_one_bar_are_refused():
    marks = {("A", 0): Mark(100, 140, 200, 200)}
    assert match_labels([text(47, 118, 196), text(48, 123, 190)], marks, above_only=True) == {}


def test_too_few_or_flat_numbers_cannot_be_compared_with_the_heights():
    marks = {("A", i): Mark(0, 10, 100 * i, 100 * i) for i in range(4)}
    assert fits_the_heights({("A", i): 30.0 - 10 * i for i in range(3)}, marks) == {}
    flat = {("A", i): Mark(0, 10, 100 + i, 100 + i) for i in range(4)}
    assert fits_the_heights({("A", i): 30.0 - i for i in range(4)}, flat) == {}


def test_numbers_that_grow_downwards_are_refused():
    marks = {("A", i): Mark(0, 10, 100 * i, 100 * i) for i in range(5)}
    assert fits_the_heights({("A", i): 10.0 * i for i in range(5)}, marks) == {}


def test_a_printed_value_needs_its_reason():
    with pytest.raises(ValueError, match="reason"):
        Value("A", "Mon", 4, "printed", "")
    assert Value("A", "Mon", 4, "printed", PRINTED).is_shown
