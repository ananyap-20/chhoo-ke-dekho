import json
import re
from pathlib import Path

import pytest

from chhoo.pipeline import build_records, check_rows, load_readings, read_pdf
from chhoo.readers import MockReader
from chhoo.site import render_page
from chhoo.synthetic import SPECS

ANSWERS = Path("data/mock/answers.json")
LINK = "synthetic:generated-by-this-repo"


class OtherReader(MockReader):
    name = "other"
    is_mock = False


class CountingReader(MockReader):
    calls = 0

    def read_whole(self, image, graph_id):
        self.calls += 1
        return super().read_whole(image, graph_id)


class BrokenReader(MockReader):
    def read_whole(self, image, graph_id):
        return "I cannot help with that"


def test_full_mock_flow_from_pdf_to_checked_web_page(synthetic, tmp_path, read_text):
    folder, truth = synthetic
    pdf = folder / "synthetic.pdf"
    readings = read_pdf(pdf, LINK, MockReader(ANSWERS), tmp_path / "readings.jsonl")
    records = build_records(readings, check_rows(pdf, readings, read_text))
    html = render_page(records)

    assert len(records) == len(SPECS)
    assert all(r.is_mock and r.status == "checked" for r in records)
    assert "MOCK" in html and html.count("<table>") == len(SPECS)

    for record in records:
        graph = truth["graphs"][record.id]
        limit = 0.02 * (max(graph["y_axis"]["ticks"]) - min(graph["y_axis"]["ticks"]))
        for value in (v for v in record.values if v.status == "accepted"):
            true = graph["values"][value.series][graph["categories"].index(value.category)]
            assert abs(value.value - true) <= limit
            assert [value.series, value.category] not in graph["unreadable"]
    # Girls 2001 on the damaged graph: true 46, Patram said 30.
    damaged = next(r for r in records if r.id == "synthetic-p018-g1")
    girls = next(v for v in damaged.values if (v.series, v.category) == ("Girls", "2001"))
    assert (girls.value, girls.status) == (None, "not_reliable")
    assert "Could not be checked. Ask a teacher." in html


def test_numbers_that_were_not_checked_are_never_shown(small_pdf, tmp_path):
    html = render_page(build_records(read_pdf(small_pdf, LINK, MockReader(ANSWERS), tmp_path / "r.jsonl")))
    assert set(re.findall(r"<td>(.*?)</td>", html)) == {"Could not be checked. Ask a teacher."}


def test_saved_areas_of_another_pdf_are_refused(small_pdf, tmp_path):
    class FindsNothing(MockReader):
        def find_areas(self, page, page_id):
            return []
    out = tmp_path / "readings.jsonl"
    assert read_pdf(small_pdf, LINK, FindsNothing(ANSWERS), out) == []
    other = tmp_path / small_pdf.name
    other.write_bytes(small_pdf.read_bytes() + b"\n% another edition")
    with pytest.raises(ValueError, match="different reader or PDF"):
        read_pdf(other, LINK, MockReader(ANSWERS), out)


def test_checking_refuses_another_pdf(small_pdf, synthetic, tmp_path, read_text):
    rows = read_pdf(small_pdf, LINK, MockReader(ANSWERS), tmp_path / "r.jsonl")
    with pytest.raises(ValueError, match="not the PDF"):
        check_rows(synthetic[0] / "synthetic.pdf", rows, read_text)


def test_a_direct_question_is_asked_only_for_a_doubtful_value(small_pdf, tmp_path):
    rows = read_pdf(small_pdf, LINK, MockReader(ANSWERS), tmp_path / "r.jsonl")
    asked = [(r["graph_id"], d["series"], d["category"]) for r in rows for d in r["direct"]]
    assert asked == [("synthetic-p006-g1", "Height", "3")]


def test_unclear_answer_is_not_reliable_and_has_no_number(small_pdf, tmp_path):
    records = build_records(read_pdf(small_pdf, LINK, MockReader(ANSWERS), tmp_path / "r.jsonl"))
    bad = [(v.category, v.value) for r in records for v in r.values if v.status == "not_reliable"]
    assert bad == [("3", None)]


def test_a_stopped_run_resumes_without_repeating_graphs(small_pdf, tmp_path):
    out = tmp_path / "readings.jsonl"
    read_pdf(small_pdf, LINK, MockReader(ANSWERS), out)
    lines = out.read_text(encoding="utf-8").splitlines()
    # Simulate a crash: 3 whole lines saved, the 4th cut in the middle.
    out.write_text("\n".join(lines[:3]) + "\n" + lines[3][:40], encoding="utf-8")

    reader = CountingReader(ANSWERS)
    rows = read_pdf(small_pdf, LINK, reader, out)

    assert reader.calls == len(lines) - 3
    assert [r["graph_id"] for r in rows] == [json.loads(line)["graph_id"] for line in lines]
    assert len(load_readings(out)) == len(lines)


def test_mock_and_real_readings_can_never_mix(small_pdf, tmp_path):
    out = tmp_path / "readings.jsonl"
    read_pdf(small_pdf, LINK, MockReader(ANSWERS), out)
    with pytest.raises(ValueError, match="different reader or PDF"):
        read_pdf(small_pdf, LINK, OtherReader(ANSWERS), out)


def test_damage_in_the_middle_of_the_file_is_reported(tmp_path):
    out = tmp_path / "readings.jsonl"
    out.write_text('{"broken\n{"graph_id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_readings(out)


def test_unusable_answer_becomes_a_failed_graph_with_a_reason(small_pdf, tmp_path):
    records = build_records(read_pdf(small_pdf, LINK, BrokenReader(ANSWERS), tmp_path / "r.jsonl"))
    assert all(r.status == "failed" and r.reason and not r.values for r in records)
    assert "could not be read" in render_page(records)


def test_web_page_escapes_text_that_came_from_a_model(small_pdf, tmp_path):
    row = read_pdf(small_pdf, LINK, MockReader(ANSWERS), tmp_path / "r.jsonl")[0]
    nasty = row["whole_raw"].replace("Rainfall", "<script>alert(1)</script>")
    html = render_page(build_records([{**row, "whole_raw": nasty}]))
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_a_different_pdf_with_the_same_name_is_refused(small_pdf, tmp_path):
    out = tmp_path / "readings.jsonl"
    read_pdf(small_pdf, LINK, MockReader(ANSWERS), out)
    other = tmp_path / small_pdf.name
    other.write_bytes(small_pdf.read_bytes() + b"\n% another edition")
    with pytest.raises(ValueError, match="different reader or PDF"):
        read_pdf(other, LINK, MockReader(ANSWERS), out)


def test_a_cut_inside_a_special_character_only_loses_the_last_line(tmp_path):
    out = tmp_path / "readings.jsonl"
    out.write_bytes(b'{"a": 1}\n{"t": "\xc2')
    assert load_readings(out) == [{"a": 1}]


def test_unusual_line_separators_in_an_answer_are_safe(tmp_path):
    out = tmp_path / "readings.jsonl"
    out.write_text('{"t": "a\u2028b\u0085c"}\n', encoding="utf-8")
    assert load_readings(out) == [{"t": "a\u2028b\u0085c"}]


def test_a_crash_while_resuming_keeps_the_saved_readings(small_pdf, tmp_path, monkeypatch):
    out = tmp_path / "readings.jsonl"
    read_pdf(small_pdf, LINK, MockReader(ANSWERS), out)
    before = out.read_bytes()

    def half_write(path, text, **_):
        path.write_bytes(text.encode()[:100])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", half_write)
    with pytest.raises(OSError):
        read_pdf(small_pdf, LINK, MockReader(ANSWERS), out)
    assert out.read_bytes() == before


def test_a_different_source_link_is_refused(small_pdf, tmp_path):
    out = tmp_path / "readings.jsonl"
    read_pdf(small_pdf, LINK, MockReader(ANSWERS), out)
    with pytest.raises(ValueError, match="source link"):
        read_pdf(small_pdf, "https://example.org/other.pdf", MockReader(ANSWERS), out)
