"""Make the page where a person counts the graphs and types true values: python graph_test.py

It builds output/graph_test/index.html. The results are printed by evaluate.py.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from chhoo.finder_score import label_page_html
from chhoo.pipeline import PAGE_DPI, PDF_POINTS_PER_INCH

PAGES = Path("data/graph_test_pages.json")
PDF_FOLDER = Path("pages")  # never committed
OUTPUT = Path("output/graph_test/index.html")
DOWNLOAD_SECONDS = 120


def pages_to_label(plan: dict) -> dict[str, str]:
    """Only the 30 test pages. The tuning pages need no labels."""
    return {page: group for page, group in page_groups(plan).items() if group == "test"}


def page_groups(plan: dict) -> dict[str, str]:
    """Page id -> 'test' or 'tuning'."""
    parts = (("test_with_graphs", "test"), ("test_without_graphs", "test"), ("tuning", "tuning"))
    return {f"{doc}-p{number:03d}": group for part, group in parts
            for doc, numbers in plan[part].items() for number in numbers}


def get_pdf(name: str, document: dict) -> Path:
    path = PDF_FOLDER / f"{name}.pdf"
    if not path.exists():
        print(f"Downloading {document['title']} ...")
        with urllib.request.urlopen(document["url"], timeout=DOWNLOAD_SECONDS) as reply:
            content = reply.read()
        PDF_FOLDER.mkdir(exist_ok=True)
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != document["sha256"]:
        raise SystemExit(f"{path} is not the exact file we tested. Delete it and run again, or download it by hand "
                         f"from {document['url']}")
    return path


def page_images(plan: dict, wanted: dict[str, str]) -> dict[str, Image.Image]:
    images = {}
    for name, document in plan["documents"].items():
        with pdfium.PdfDocument(get_pdf(name, document)) as pdf:
            for page_id in (p for p in wanted if p.startswith(f"{name}-")):
                page = pdf[int(page_id.rsplit("-p", 1)[1]) - 1]
                images[page_id] = page.render(scale=PAGE_DPI / PDF_POINTS_PER_INCH).to_pil()
    return images


def main() -> None:
    plan = json.loads(PAGES.read_text(encoding="utf-8"))
    html = label_page_html(page_images(plan, pages_to_label(plan)))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"Open this file in your browser: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
