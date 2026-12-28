"""Build the public website from saved Patram results: python build_site.py results/

Plain HTML in public/, one page for each report. It never uses MOCK answers and never copies a PDF or a page picture.
"""
from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

from chhoo.ocr import ReadText, load_ocr
from chhoo.pipeline import build_records, check_rows, load_readings
from chhoo.schema import GraphRecord
from chhoo.site import html_page, render_page
from graph_test import PAGES, get_pdf

PUBLIC = Path("public")
REPOSITORY = "https://github.com/ananyap-20/chhoo-ke-dekho"
NOT_MEASURED = "Not measured yet."


def _useful_first(records: list[GraphRecord]) -> list[GraphRecord]:
    """Graphs with the most numbers first, so a listener does not start with an empty table."""
    return sorted(records, key=lambda r: (-sum(v.is_shown for v in r.values), r.page))


def _credit(document: dict) -> str:
    return (f'<p>Source of the graphs: <a href="{escape(document["url"])}">{escape(document["title"])}</a>, '
            f'{escape(document["publisher"])}. The report allows reproduction with acknowledgement. '
            "This is a government report, not a textbook. This page is not made or checked by the ministry.</p>")


def report_page(document: dict, records: list[GraphRecord], pages: list[int]) -> str:
    html = render_page(_useful_first(records), f"Graphs from {document['title']}", pages)
    home = '<p><a class="top" href="index.html">Home</a></p>\n'
    return html.replace("</h1>\n", f"</h1>\n{home}{_credit(document)}\n", 1)


def home_page(reports: list[tuple[str, dict, list[GraphRecord]]], evaluation: str) -> str:
    items = ""
    for name, document, records in reports:
        values = [value for record in records for value in record.values]
        shown = sum(value.is_shown for value in values)
        some = sum(any(value.is_shown for value in record.values) for record in records)
        items += (f'<li><a class="button" href="{name}.html">{escape(document["title"])}</a>: {len(records)} graphs read. '
                  f"{some} of them show numbers. {shown} of {len(values)} numbers passed the checks, the others are hidden and marked.</li>\n")
    return html_page("Chhoo Ke Dekho: graphs a blind student can read", f"""<h1>Chhoo Ke Dekho</h1>
<p>Graphs a blind student can read, with numbers we checked.</p>
<p>A screen reader skips the graphs in a book or report. This project turns every bar and line graph in a PDF into one sentence,
key facts and a table that works with TalkBack and with a keyboard.</p>
<h2>Read the graphs</h2>
<ul>
{items}</ul>
<h2>Why some numbers are hidden</h2>
<p>An Indian AI model, Patram 1.5, reads each graph. AI can say a wrong number and sound sure, and a blind student cannot see the mistake.
So plain code measures the bars and points in the picture. If the two do not agree, the number is hidden and the page says
“Could not be checked. Ask a teacher.”</p>
<h2>Try your own PDF</h2>
<p>Patram needs a large graphics card, so this website cannot read new files. The steps to run it free on Kaggle are in the
<a href="{REPOSITORY}#try-your-own-pdf">instructions in the code repository</a>.</p>
<h2>Test results</h2>
<div class="table" role="region" tabindex="0" aria-label="Test results"><pre>{escape(evaluation.strip() or NOT_MEASURED)}</pre></div>
<h2>About</h2>
<p>Built for the Patram Innovision Hackathon by BharatGen, Track 4. No student has tested it yet. <a href="{REPOSITORY}">Code and method</a>.</p>""")


def build(folder: Path, public: Path, read_text: ReadText, plan: dict, find_pdf=get_pdf) -> list[Path]:
    rows, areas = load_readings(folder / "readings.jsonl"), load_readings(folder / "readings.areas.jsonl")
    if not rows:
        raise SystemExit(f"No readings in {folder}. Run the Kaggle cell first.")
    if any(row["is_mock"] for row in rows):
        raise SystemExit("These are MOCK answers. The public website shows only real readings.")
    reports, written = [], []
    public.mkdir(parents=True, exist_ok=True)
    for name, document in plan["documents"].items():
        own = sorted((row for row in rows if row["pdf_sha256"] == document["sha256"]), key=lambda r: (r["page"], r["graph_id"]))
        if not own:
            continue
        records = build_records(own, check_rows(find_pdf(name, document), own, read_text))
        pages = sorted({int(row["page"].rsplit("-p", 1)[1]) for row in areas if row["pdf_sha256"] == document["sha256"]})
        written.append(public / f"{name}.html")
        written[-1].write_text(report_page(document, records, pages), encoding="utf-8")
        reports.append((name, document, records))
    evaluation = folder / "evaluation.txt"
    written.append(public / "index.html")
    written[-1].write_text(home_page(reports, evaluation.read_text(encoding="utf-8") if evaluation.exists() else ""), encoding="utf-8")
    return written


if __name__ == "__main__":
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    for path in build(results, PUBLIC, load_ocr(), json.loads(PAGES.read_text(encoding="utf-8"))):
        print(f"Wrote {path}")
