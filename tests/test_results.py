import json

import pytest

from chhoo.results import (MISSING, Tally, benchmark_lines, cost_per_1000_pages, damage_lines, find_box, label_truth, precision_lines, right_answer, score_label, speed_lines,
                           tally)
from chhoo.schema import Value


def value(series, category, number, status="accepted"):
    return Value(series, category, number, status, "" if status == "accepted" else "why")


def test_patram_alone_and_with_checks_are_counted_on_the_same_values():
    truth = {("A", "x"): 50, ("A", "y"): 20, ("A", "z"): 70, ("A", "w"): 10}
    patram = {("A", "x"): 51, ("A", "y"): 40, ("A", "z"): 70, ("A", "w"): None}
    checked = (value("A", "x", 51), value("A", "y", None, "not_reliable"), value("A", "z", None, "not_reliable"),
               value("A", "w", None, "not_reliable"))
    alone, with_checks = tally(truth, patram, checked, allowed=2)
    assert alone == Tally(values=4, correct=2, wrong=1, hidden=0)
    assert with_checks == Tally(values=4, correct=1, wrong=0, hidden=1)


def test_an_unreadable_answer_counts_as_no_answer():
    alone, with_checks = tally({("A", "x"): 5}, {}, (), allowed=1)
    assert alone == with_checks == Tally(1, 0, 0, 0)


def test_the_limit_is_two_percent_of_the_axis_and_exact_without_an_axis():
    assert right_answer(51.9, 50, 2) and not right_answer(52.1, 50, 2)
    assert right_answer(26.6, 26.6, 0) and not right_answer(26.5, 26.6, 0)


LABEL = {"which": 1, "categories": ["2001", "2011"], "series": ["Male", "Female"], "values": [10, 20, 30, 40],
         "axis": [0, 100], "printed": False, "box": [0, 0, 100, 100]}


def test_a_label_gives_four_true_values_and_blank_ones_are_left_out():
    truth, allowed = label_truth(LABEL)
    assert truth == {("Male", "2001"): 10, ("Male", "2011"): 20, ("Female", "2001"): 30, ("Female", "2011"): 40}
    assert allowed == 2
    truth, allowed = label_truth({**LABEL, "axis": None, "values": [10, None, 30, 40]})
    assert len(truth) == 3 and allowed == 0


def reading(values, box=(1, 1, 99, 99), series=("Male", "Female"), categories=("2001", "2005", "2011")):
    raw = {"graph_type": "bar", "title": "", "x_axis": {}, "y_axis": {"ticks": [0, 50, 100]}, "series": list(series),
           "categories": list(categories), "values": dict(zip(series, values))}
    return {"graph_id": "g", "box": list(box), "whole_raw": json.dumps(raw)}


def test_labels_are_matched_to_the_reading_by_name():
    checked = tuple(value(s, c, n) for s, row in (("Male", (10, 15, 20)), ("Female", (30, 35, 60)))
                    for c, n in zip(("2001", "2005", "2011"), row))
    alone, with_checks = score_label(LABEL, reading([[10, 15, 20], [30, 35, 60]]), checked)
    assert alone == with_checks == Tally(4, 3, 1, 0)


def test_a_right_number_under_a_wrong_name_is_wrong():
    row = reading([[10, 15, 20], [30, 35, 40]], series=("Men", "Female"))
    checked = tuple(value(s, c, n) for s, line in (("Men", (10, 15, 20)), ("Female", (30, 35, 40)))
                    for c, n in zip(("2001", "2005", "2011"), line))
    alone, _ = score_label(LABEL, row, checked)
    assert (alone.correct, alone.wrong) == (2, 2)


def test_one_series_without_a_name_is_matched_to_the_only_series():
    label = {**LABEL, "series": ["", ""], "values": [10, 20, None, None]}
    alone, _ = score_label(label, reading([[10, 15, 20]], series=("Rate",)), ())
    assert (alone.values, alone.correct) == (2, 2)


def test_a_graph_nobody_read_gives_no_numbers():
    alone, with_checks = score_label(LABEL, None, ())
    assert alone == with_checks == Tally(4, 0, 0, 0)


def test_a_box_is_found_by_its_place():
    rows = [reading([[1, 1, 1]] * 2, box=(0, 0, 50, 50)), reading([[1, 1, 1]] * 2, box=(200, 200, 400, 400))]
    assert find_box(rows, [205, 195, 400, 405]) is rows[1]
    assert find_box(rows, [60, 60, 190, 190]) is None


@pytest.mark.parametrize("lines", [damage_lines([]), benchmark_lines([]), precision_lines([], [], []), speed_lines([], [])])
def test_what_was_not_measured_says_so(lines):
    assert MISSING in " ".join(lines) and MISSING == "NOT MEASURED YET"


def test_speed_and_cost_show_their_formula():
    areas = [{"page": "a", "group": "test", "heron_seconds": 1, "areas": [{"seconds": 4}]},
             {"page": "b", "group": "test", "heron_seconds": 1, "areas": []},
             {"page": "t", "group": "tuning", "heron_seconds": 100, "areas": []}]
    readings = [{"graph_id": "a-g1", "group": "test", "page": 1, "seconds": 54, "whole_seconds": 40, "direct": [{"seconds": 14}]}]
    text = "\n".join(speed_lines(areas, readings))
    assert "2 pages in 60 seconds: 2.00 pages for each minute" in text
    assert "1000 / 2.00 / 60 x $0.70 = $5.83" in text
    assert cost_per_1000_pages(2) == pytest.approx(5.833, abs=0.001)


def test_the_benchmark_says_what_it_is():
    rows = [{"id": str(i), "kind": "bar", "part": "human", "right": i < 3, "seconds": 2} for i in range(4)]
    text = "\n".join(benchmark_lines(rows))
    assert "3 of 4" in text and "ChartQA" in text and "seen" in text


def test_the_4_bit_failure_is_reported():
    text = "\n".join(precision_lines([], [], [{"precision": "4-bit", "error": "RuntimeError: x"}]))
    assert "RuntimeError: x" in text


def test_the_4_bit_test_compares_the_same_graphs_only():
    raw = lambda n: json.dumps({"graph_type": "bar", "title": "", "x_axis": {}, "y_axis": {"ticks": [0, 50]}, "series": ["S"], "categories": ["a"], "values": {"S": [n]}})
    full = [{"graph_id": f"synthetic-p{i:03d}-g1", "raw": raw(1), "seconds": 40} for i in range(1, 20)]
    four = [{"graph_id": f"synthetic-p{i:03d}-g1", "raw": raw(1), "seconds": 20} for i in range(1, 3)]
    loads = [{"precision": "full", "peak_gib": [8, 7]}, {"precision": "4-bit", "peak_gib": [5, 0]}]
    text = "\n".join(precision_lines(full, four, loads))
    assert "2 graphs" in text and "15.0 GiB" in text and "5.0 GiB" in text and "40.0 s" in text


def test_the_name_of_a_single_series_is_not_on_the_picture_so_any_name_is_right():
    import json
    from chhoo.results import alone_on_synthetic, truth_of
    from chhoo.synthetic import SPECS
    number = next(i for i, spec in enumerate(SPECS, start=1) if len(spec.values) == 1)
    spec = SPECS[number - 1]
    answer = {"graph_type": "bar", "title": "", "series": ["Another name"], "categories": list(spec.categories),
              "values": {"Another name": list(truth_of(spec).values())}}
    found = alone_on_synthetic({"raw": json.dumps(answer)}, number)
    assert found.correct == found.values and found.wrong == 0
    answer["categories"] = [f"other {c}" for c in spec.categories]
    assert alone_on_synthetic({"raw": json.dumps(answer)}, number).correct == 0
