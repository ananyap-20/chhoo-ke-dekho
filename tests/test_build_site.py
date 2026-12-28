"""The public website: real readings only, every link works, nothing hidden silently. Invented answers, for tests only."""
import hashlib
import json
import re

import pytest
from PIL import Image

import build_site
from chhoo.pipeline import to_line

ANSWER = json.dumps({"graph_type": "bar", "title": "<b>T</b>", "x_axis": {"label": "Year"}, "y_axis": {"label": "Rate", "ticks": [0, 50]},
                     "series": ["A"], "categories": ["x", "y"], "values": {"A": [10, "unclear"]}})


@pytest.fixture
def made(tmp_path):
    pdf = tmp_path / "d.pdf"
    Image.new("RGB", (200, 200), "white").save(pdf)
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    plan = {"documents": {"d": {"title": "Report", "publisher": "Ministry", "url": "https://example.org/d.pdf", "sha256": sha}}}

    def go(is_mock=False, evaluation=None):
        folder = tmp_path / "results"
        folder.mkdir(exist_ok=True)
        row = {"graph_id": "d-p001-g1", "box": [0, 0, 150, 150], "whole_raw": ANSWER, "direct": [], "is_mock": is_mock,
               "source_link": "https://example.org/d.pdf", "page": 1, "pdf_sha256": sha}
        (folder / "readings.jsonl").write_text(to_line(row))
        (folder / "readings.areas.jsonl").write_text(to_line({"page": "d-p001", "pdf_sha256": sha, "areas": []}))
        if evaluation:
            (folder / "evaluation.txt").write_text(evaluation)
        build_site.build(folder, tmp_path / "public", lambda image: [], plan, lambda name, document: pdf)
        return {path.name: path.read_text() for path in (tmp_path / "public").iterdir()}
    return go


def test_mock_answers_are_refused(made):
    with pytest.raises(SystemExit, match="MOCK"):
        made(is_mock=True)


def test_every_link_leads_somewhere(made):
    pages = made()
    for html in pages.values():
        for link in re.findall(r'href="([^"]+)"', html):
            name, _, part = link.partition("#")
            if link.startswith("https://"):
                continue
            target = pages[name] if name else html
            assert not part or f'id="{part}"' in target


def test_unchecked_numbers_are_hidden_with_a_message_and_the_source_is_named(made):
    page = made()["d.html"]
    assert "<td>10</td>" not in page and "about 10" not in page
    assert page.count("Could not be checked. Ask a teacher.") >= 2
    assert "Ministry" in page and "acknowledgement" in page and "<b>T</b>" not in page


def test_no_script_no_outside_file_and_the_results_are_shown(made):
    pages = made(evaluation="Wrong numbers shown 0 of 9")
    assert "Wrong numbers shown 0 of 9" in pages["index.html"]
    for html in pages.values():
        assert "<script" not in html and "src=" not in html and "MOCK" not in html


def test_missing_results_say_so(made):
    assert build_site.NOT_MEASURED in made()["index.html"]
