"""Test automatic graph finding: make a page for counting graphs, typing true values and judging boxes, then count."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

GROUPS = ("test", "tuning")
VERDICTS = ("full", "cut", "wrong")
TEMPLATE = Path(__file__).with_name("label_page.html")
JPEG_QUALITY = 80


def _picture_data(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=JPEG_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def label_page_html(images: dict[str, Image.Image]) -> str:
    """One file with the page pictures. It holds no box and no answer: the person loads the Kaggle file at the end."""
    pages = [{"page": name, "pick": int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)} for name in sorted(images)]
    run = hashlib.sha256(json.dumps(pages).encode()).hexdigest()[:12]
    data = json.dumps({"run": run, "pages": pages, "pictures": {name: _picture_data(image) for name, image in images.items()}})
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data.replace("<", "\\u003c"))


def _check(page: dict) -> None:
    count = page["count"]
    whole_number = isinstance(count, int) and not isinstance(count, bool) and count >= 0
    if not whole_number or page["group"] not in GROUPS or any(a["verdict"] not in VERDICTS for a in page["areas"]):
        raise ValueError(f"The labels for {page['page']} are not finished")


def _score_group(pages: list[dict]) -> dict:
    tally = {v: sum(a["verdict"] == v for p in pages for a in p["areas"]) for v in VERDICTS}
    spare = {p["page"]: p["count"] - sum(a["verdict"] in ("full", "cut") for a in p["areas"]) for p in pages}
    return {"pages": len(pages), "graphs": sum(p["count"] for p in pages), "found": tally["full"],
            "cut_off": tally["cut"], "missed": sum(max(0, n) for n in spare.values()), "wrong": tally["wrong"],
            "conflicts": [page for page, n in spare.items() if n < 0]}


def score(pages: list[dict]) -> dict[str, dict]:
    for page in pages:
        _check(page)
    grouped = {group: [p for p in pages if p["group"] == group] for group in GROUPS}
    return {group: _score_group(members) for group, members in grouped.items() if members}


def report(pages: list[dict]) -> str:
    names = {"test": "TEST PAGES", "tuning": "TUNING PAGES (used to choose settings, not a result)"}
    lines = ["Automatic graph finding. One person counted the graphs and judged the boxes by eye."]
    for group, r in score(pages).items():
        lines += ["", f"{names[group]}: {r['pages']} pages", f"Found in full: {r['found']} of {r['graphs']}",
                  f"Cut off: {r['cut_off']}", f"Missed: {r['missed']}", f"Wrong areas: {r['wrong']}"]
        lines += [f"Check {p}: more boxes were called graphs than were counted." for p in r["conflicts"]]
    changed = sum(bool(page.get("count_changed")) for page in pages)
    return "\n".join([*lines, "", f"Counts changed after the boxes were shown: {changed}"])
