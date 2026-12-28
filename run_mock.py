"""Run the full flow with MOCK answers: python run_mock.py"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from chhoo.ocr import load_ocr
from chhoo.pipeline import areas_path, build_records, check_rows, read_pdf
from chhoo.readers import MockReader
from chhoo.schema import record_to_dict
from chhoo.site import render_page
from chhoo.synthetic import make_synthetic

ROOT = Path(__file__).parent
ANSWERS = ROOT / "data" / "mock" / "answers.json"
OUTPUT = ROOT / "output"
SOURCE_LINK = "synthetic:generated-by-this-repo"


def main() -> None:
    truth = make_synthetic(OUTPUT / "synthetic")
    print(f"1. Drew {len(truth['graphs'])} synthetic graphs with known values")

    readings_path = OUTPUT / "mock" / "readings.jsonl"
    for old in (readings_path, areas_path(readings_path)):
        old.unlink(missing_ok=True)  # MOCK run: always start fresh
    pdf = OUTPUT / "synthetic" / "synthetic.pdf"
    rows = read_pdf(pdf, SOURCE_LINK, MockReader(ANSWERS), readings_path)
    print(f"2. Saved {len(rows)} MOCK readings")

    records = build_records(rows, check_rows(pdf, rows, load_ocr()))
    (OUTPUT / "mock" / "graphs.json").write_text(
        json.dumps([record_to_dict(r) for r in records], indent=2, ensure_ascii=False), encoding="utf-8")
    counts = Counter(value.status for record in records for value in record.values)
    print(f"3. Measured the pixels and built {len(records)} graph records. Values: {dict(counts)}")

    page = OUTPUT / "mock" / "index.html"
    page.write_text(render_page(records), encoding="utf-8")
    print(f"4. Wrote the web page: {page}")
    print("These are MOCK answers. They say nothing about Patram's accuracy.")


if __name__ == "__main__":
    main()
