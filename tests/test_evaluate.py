"""evaluate.py with small made-up result files. MOCK, for tests only."""
import json

import pytest

import evaluate
from chhoo.results import MISSING
from chhoo.synthetic import SPECS, truth_of


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_without_any_result_every_part_says_not_measured(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(evaluate, "MEASURED", tmp_path / "none.json")
    evaluate.main(["--results", str(tmp_path)])
    text = capsys.readouterr().out
    parts = text.split("\n\n")
    for title in ("Checks on synthetic", "Damage tests", "Finding graphs", "Real graphs on the test pages", "Synthetic graphs, answers from Patram",
                  "Tuning graphs, answers from Patram", "Public benchmark", "4-bit or full", "Speed and cost"):
        part = next(p for p in parts if p.startswith(title))
        assert MISSING in part, part


def synthetic_row(number, change=0.0):
    spec = SPECS[number - 1]
    values = {s: [v + change for v in row] for s, row in spec.values.items()}
    raw = {"graph_type": spec.graph_type, "title": "", "x_axis": {}, "y_axis": {"ticks": list(spec.ticks)}, "series": list(spec.values),
           "categories": list(spec.categories), "values": values}
    return {"graph_id": f"synthetic-p{number:03d}-g1", "raw": json.dumps(raw), "seconds": 1}


def test_real_answers_on_synthetic_graphs_are_compared_with_and_without_checks(tmp_path, read_text):
    size = SPECS[1].ticks[-1] - SPECS[1].ticks[0]
    write(tmp_path / "synthetic_full.jsonl", [synthetic_row(1), synthetic_row(2, change=0.1 * size)])
    lines = evaluate.synthetic_lines(tmp_path, read_text)
    wrong = next(line for line in lines if "Wrong numbers shown" in line)
    total, bad = len(truth_of(SPECS[0])) + len(truth_of(SPECS[1])), len(truth_of(SPECS[1]))
    assert f"{bad} of {total}" in wrong and f"0 of {total}" in wrong


def _page(name, count, graph=None):
    return {"page": name, "group": "test", "count": count, "count_changed": False, "judged": False, "areas": [], "graph": graph}


def test_with_unjudged_boxes_only_the_counts_are_compared(tmp_path):
    pages = [_page("d-p001", 1), _page("d-p002", 0), _page("d-p003", 2)]
    (tmp_path / "graph_labels.json").write_text(json.dumps({"finished": False, "pages": pages}))
    assert MISSING in "\n".join(evaluate.finding_lines(tmp_path))
    kinds = {"d-p001": ["bar", "other"], "d-p002": [], "d-p003": ["line"]}
    (tmp_path / "readings.areas.jsonl").write_text("".join(
        json.dumps({"page": name, "areas": [{"kind": kind} for kind in found]}) + "\n" for name, found in kinds.items()))
    text = "\n".join(evaluate.finding_lines(tmp_path))
    assert "nobody judged the boxes" in text and "counted by the person: 3. Graphs found by the computer: 2" in text
    assert "at least one: 2 of 2" in text and "found none: 1 of 1" in text and "same count: 2 of 3" in text


def test_without_a_judged_box_the_place_on_the_page_is_used_only_if_the_counts_agree():
    rows = [{"graph_id": "d-p001-g1", "box": [0, 500, 9, 600]}, {"graph_id": "d-p001-g2", "box": [0, 0, 9, 90]}]
    graph = {"which": 1, "box": None}
    assert evaluate._typed_box(_page("d-p001", 2, graph), rows) == [0, 0, 9, 90]
    assert evaluate._typed_box(_page("d-p001", 3, graph), rows) is None
    assert evaluate._typed_box(_page("d-p001", 3, {"which": 1, "box": [1, 2, 3, 4]}), rows) == [1, 2, 3, 4]


def test_real_graphs_use_the_typed_values_and_name_every_graph(tmp_path, monkeypatch):
    graph = {"which": 1, "series": ["S", "S"], "categories": ["a", "b"], "values": [10, 20, None, None], "axis": [0, 50], "printed": False,
             "box": [0, 0, 9, 9]}
    pages = [{"page": "d-p001", "group": "test", "count": 1, "judged": True, "areas": [], "graph": graph},
             {"page": "d-p002", "group": "test", "count": 1, "judged": True, "areas": [], "graph": {**graph, "box": None}}]
    (tmp_path / "graph_labels.json").write_text(json.dumps({"finished": True, "pages": pages}))
    raw = {"graph_type": "bar", "title": "", "x_axis": {}, "y_axis": {"ticks": [0, 50]}, "series": ["S"], "categories": ["a", "b"], "values": {"S": [10, 40]}}
    write(tmp_path / "readings.jsonl", [{"graph_id": "d-p001-g1", "page": 1, "box": [0, 0, 9, 9], "whole_raw": json.dumps(raw)}])
    monkeypatch.setattr(evaluate, "checks_of", lambda rows, read_text: {})
    text = "\n".join(evaluate.real_lines(tmp_path, None))
    assert "1 of 4" in text and "d-p002: the graph was not found or not read" in text


@pytest.mark.parametrize("same", [True, False])
def test_the_saved_check_says_if_the_code_changed(same, tmp_path, monkeypatch):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"code": evaluate.code_print() if same else "old", "date": "2026-12-28", "measured": {"bar: wrong answer hidden": 5}, "printed": {"wrong answers tried": 9},
                                "graphs": {"measured": 10, "printed": 10}, "tuning": {}}))
    monkeypatch.setattr(evaluate, "MEASURED", path)
    text = "\n".join(evaluate.check_lines())
    assert ("The checks changed after this" in text) is not same and "0 of 5" in text and "0 of 9" in text
