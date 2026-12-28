"""The notebook for judges, with a fake reader and an invented PDF. No GPU."""
import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

import website
from chhoo import ocr
from chhoo.finder import Picture
from chhoo.patram_reader import PatramReader

ANSWER = json.dumps({"graph_type": "bar", "title": "T", "x_axis": {}, "y_axis": {"ticks": [0, 50]}, "series": ["A"], "categories": ["x"], "values": {"A": [10]}})
spec = importlib.util.spec_from_file_location("try_your_pdf", "kaggle/try_your_pdf.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_a_pdf_becomes_an_accessible_page(tmp_path, monkeypatch):
    (tmp_path / "in").mkdir()
    Image.new("RGB", (300, 300), "white").save(tmp_path / "in" / "my_book.pdf")
    ask = lambda image, prompt, limit: "bar" if "one word: bar" in prompt else ANSWER
    monkeypatch.setattr(website, "live_reader", lambda: PatramReader(ask, lambda page: [Picture((0, 0, 200, 200), 0.9)], {}))
    monkeypatch.setattr(ocr, "load_ocr", lambda: lambda image: [])
    [page] = script.main(tmp_path / "in", tmp_path / "out" / "accessible_pages")
    html = page.read_text(encoding="utf-8")
    assert "Graphs from my book" in html and "Could not be checked. Ask a teacher." in html and "MOCK" not in html
    assert (tmp_path / "out" / "accessible_pages.zip").exists()


def test_it_explains_what_is_missing(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="No PDF"):
        script.main(tmp_path, tmp_path / "o")
    (tmp_path / "a.pdf").write_bytes(b"%PDF-")
    monkeypatch.setattr(website, "live_reader", lambda: None)
    with pytest.raises(SystemExit, match="GPU T4 x2"):
        script.main(tmp_path, tmp_path / "o")


def test_the_notebook_is_valid_and_holds_no_token():
    text = Path("kaggle/try_your_pdf.ipynb").read_text(encoding="utf-8")
    assert json.loads(text)["nbformat"] == 4 and "hf_" not in text
