"""The accessible web page. Plain HTML: no script, nothing loaded from outside, works with TalkBack and keyboard."""
from __future__ import annotations

from collections.abc import Iterable
from html import escape

from chhoo.checking import FOUND, PRINTED
from chhoo.schema import Axis, GraphRecord, Value
from chhoo.summary import key_facts, summary_sentence

MOCK_NOTICE = ('<p class="notice"><strong>MOCK: these are saved sample answers, not readings from Patram. '
               "Do not use these numbers.</strong></p>")
MISSING_TEXT = "Could not be checked. Ask a teacher."  # never hide a number silently
WIDE_TABLE = 3  # with more series the table can be wider than a phone, so the keyboard must be able to scroll it
STYLE = """
:root { color-scheme: light dark; --text: #161616; --back: #fff; --line: #6b6b6b; --head: #eef2f7; --link: #0b3d91; }
@media (prefers-color-scheme: dark) { :root { --text: #f2f2f2; --back: #121212; --line: #9a9a9a; --head: #24303f; --link: #a9c8ff; } }
* { box-sizing: border-box; }
body { margin: 0; font: 1.125rem/1.6 system-ui, sans-serif; color: var(--text); background: var(--back); overflow-wrap: anywhere; }
main, header, footer { max-width: 46rem; margin: 0 auto; padding: 1rem; }
h1, h2, h3 { line-height: 1.25; }
section { border-top: 2px solid var(--line); padding-top: .5rem; margin-top: 2rem; }
a { color: var(--link); }
nav a, .top, .button { display: inline-block; min-height: 2.75rem; padding: .5rem 0; }
.skip { position: absolute; left: 1rem; top: -4rem; background: var(--back); padding: .75rem 1rem; }
.skip:focus { top: .5rem; }
:focus-visible { outline: 3px solid var(--link); outline-offset: 3px; }
.table { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
caption { text-align: left; font-weight: bold; padding: .5rem 0; }
th, td { overflow-wrap: break-word; border: 1px solid var(--line); padding: .5rem; text-align: left; vertical-align: top; }
thead th { background: var(--head); }
.notice, [role=alert] { border: 3px solid var(--line); padding: .75rem; }
input, button { font: inherit; max-width: 100%; min-height: 2.75rem; padding: .5rem 1rem; }
"""


def html_page(title: str, body: str, script: str = "") -> str:
    """The frame shared by the graph page and the upload website."""
    return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n"
            f'<a class="skip" href="#main">Skip to the content</a>\n<main id="main" tabindex="-1">\n{body}\n</main>\n{script}</body>\n</html>\n')


def _axis_name(axis: Axis) -> str:
    return f"{axis.label} ({axis.unit})" if axis.unit else axis.label


def _one_status(record: GraphRecord) -> str:
    """"printed" or "found" if all numbers in the table have it. Then the caption says it once."""
    statuses = {value.status for value in record.values if value.is_shown}
    return statuses.pop() if len(statuses) == 1 and "accepted" not in statuses else ""


def _cell(value: Value, in_caption: str) -> str:
    if value.status == "accepted":
        return f"<td>about {value.value:.15g}</td>"
    if value.status in ("printed", "found"):
        return f"<td>{value.value:.15g}</td>" if value.status == in_caption else f"<td>{value.value:.15g}, {value.reason}</td>"
    return f"<td>{MISSING_TEXT}</td>"


def _table(record: GraphRecord) -> str:
    """One row for every category, so a screen reader says the category and the series with every number."""
    by_key, status = {(v.series, v.category): v for v in record.values}, _one_status(record)
    caption = _axis_name(record.y_axis) or record.title or "Values"
    caption += {"printed": f". The numbers in this table are {PRINTED}.",
                "found": ". These numbers are on the graph, but their place was not checked."}.get(status, "")
    head = "".join(f'<th scope="col">{escape(s)}</th>' for s in record.series)
    rows = "".join(
        f'<tr><th scope="row">{escape(c)}</th>'
        + "".join(_cell(by_key[(s, c)], status) for s in record.series) + "</tr>\n"
        for c in record.categories)
    wide = f' role="region" tabindex="0" aria-label="{escape(caption)}"' if len(record.series) > WIDE_TABLE else ""
    return (f'<div class="table"{wide}>\n'
            f"<table>\n<caption>{escape(caption)}</caption>\n"
            f'<thead><tr><th scope="col">{escape(_axis_name(record.x_axis) or "Category")}</th>{head}</tr></thead>\n'
            f"<tbody>\n{rows}</tbody>\n</table>\n</div>")


def _reasons(record: GraphRecord) -> str:
    """Say why values are missing, once per reason."""
    missing = [value for value in record.values if not value.is_shown]
    if not missing:
        return ""
    items = ""
    for reason in dict.fromkeys(value.reason for value in missing):
        same = [v for v in missing if v.reason == reason]
        names = "All values" if len(same) == len(record.values) else ", ".join(f"{v.series} {v.category}" for v in same)
        items += f"<li>{escape(names)}: {escape(reason)}</li>\n"
    return f"<h3>Why some values are missing</h3>\n<ul>\n{items}</ul>\n"


def _name(record: GraphRecord) -> str:
    return record.title or f"Graph on page {record.page}"


def _section(record: GraphRecord, place: int) -> str:
    heading = f'<h2 id="graph-{place}" tabindex="-1">{escape(_name(record))}</h2>'
    source = (f"<p>Source: {escape(record.source_link)}, page {record.page}</p>\n"
              '<p><a class="top" href="#graphs">Back to the list of graphs</a></p>')
    if record.status == "failed":
        return (f"<section>\n{heading}\n<p>This graph could not be read, so no numbers are shown. "
                f"{escape(record.reason.rstrip('.'))}.</p>\n{source}\n</section>")
    facts = "".join(f"<li>{escape(fact)}</li>\n" for fact in key_facts(record))
    return (f"<section>\n{heading}\n<p>{escape(summary_sentence(record))}</p>\n"
            f"<h3>Key facts</h3>\n<ul>\n{facts}</ul>\n<h3>Data table</h3>\n{_table(record)}\n{_reasons(record)}{source}\n</section>")


def _pages_note(pages_read: Iterable[int] | None, unclear_pages: Iterable[int]) -> str:
    note = ""
    if pages_read is not None:
        note += f"<p>Only these pages were read: {', '.join(map(str, pages_read))}.</p>\n"
    if unclear := ", ".join(f"page {number}" for number in unclear_pages):
        note += f"<p>The computer could not tell if there is a graph in a picture on {unclear}. Ask a teacher.</p>\n"
    return note


def render_page(records: list[GraphRecord], title: str = "Graphs you can read", pages_read: Iterable[int] | None = None,
                unclear_pages: Iterable[int] = ()) -> str:
    notice = MOCK_NOTICE if any(r.is_mock for r in records) else ""
    links = "".join(f'<li><a href="#graph-{i}">{escape(_name(r))}, page {r.page}</a></li>\n'
                    for i, r in enumerate(records, start=1))
    listing = f"<ol>\n{links}</ol>" if records else "<p>No bar or line graph was found.</p>"
    how = (f"<p>An AI model, Patram, read these graphs. A number after “about” was also measured on the picture. "
           f"“{PRINTED.capitalize()}” means a second tool read the same number at the same place. "
           f"“{FOUND.capitalize()}” means a second tool read the same number somewhere on the graph, but nothing could check that it belongs "
           "to this bar or point. Ask a teacher if it matters. "
           "Titles and names were read by the AI and were not checked. Some graphs may have been missed.</p>")
    body = "\n".join(_section(r, i) for i, r in enumerate(records, start=1))
    return html_page(title, f"<h1>{escape(title)}</h1>\n{notice}\n{how}\n{_pages_note(pages_read, unclear_pages)}"
                            f'<nav aria-labelledby="graphs">\n<h2 id="graphs" tabindex="-1">List of graphs</h2>\n{listing}\n</nav>\n{body}')
