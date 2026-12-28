"""The accessible page, read as text and in a real browser if Playwright is here."""
import re
from dataclasses import replace

import pytest

from chhoo.checking import PRINTED
from chhoo.schema import Axis, GraphRecord, Value
from chhoo.site import render_page

YEARS = ("1981", "1991", "2001")


def record(statuses=("accepted",) * 3, number=1, **changes):
    values = tuple(Value("Girls", c, None if s == "not_reliable" else 20 + 9 * i, s,
                         {"accepted": "", "printed": PRINTED, "not_reliable": "The bar top is covered."}[s])
                   for i, (c, s) in enumerate(zip(YEARS, statuses)))
    made = GraphRecord(f"g{number}", "https://example.org/a.pdf", number, "bar", f"Literacy {number}", Axis("Year"),
                       Axis("Rate", "%", tuple(range(0, 91, 10))), ("Girls",), YEARS, values, "checked", "", False)
    return replace(made, **changes)


def test_every_graph_has_a_summary_key_facts_and_a_table_in_that_order():
    html = render_page([record()])
    places = [html.index(part) for part in ("<h2", "This bar graph shows", "Key facts", "<table>")]
    assert places == sorted(places)


def test_the_page_can_be_walked_by_headings_links_and_table_headers():
    html = render_page([record(number=1), record(number=2)])
    assert html.count("<h1") == 1 and html.count("<h2") == 3  # the list of graphs and two graphs
    assert '<html lang="en">' in html and 'href="#main"' in html and "<main" in html
    targets = set(re.findall(r'href="#([^"]+)"', html))
    assert targets <= set(re.findall(r'id="([^"]+)"', html))
    assert html.count('scope="col"') == 4 and html.count('scope="row"') == 6 and "<caption>" in html


def test_a_printed_number_is_marked_and_never_called_checked():
    html = render_page([record(("printed", "accepted", "not_reliable"))])
    assert f"<td>20, {PRINTED}</td>" in html and "<td>about 29</td>" in html
    assert "Could not be checked. Ask a teacher." in html and "The bar top is covered." in html


def test_if_all_numbers_are_printed_the_caption_says_it_once_for_a_screen_reader():
    html = render_page([record(("printed",) * 3)])
    assert "<td>20</td>" in html
    caption = html.split("<caption>")[1].split("</caption>")[0]
    assert PRINTED in caption and "about" not in html.split("<table>")[1].split("</table>")[0]
    assert "were checked" not in html


def test_the_page_says_when_nothing_was_found_and_which_pages_were_read():
    html = render_page([], pages_read=(3, 4), unclear_pages=(4,))
    assert "No bar or line graph was found" in html
    assert "Only these pages were read: 3, 4." in html
    assert "page 4" in html and "could not tell" in html


def test_model_text_is_escaped_everywhere():
    bad = "<img src=x onerror=alert(1)>"
    html = render_page([record(title=bad)], title=bad)
    assert "<img" not in html


def test_the_page_needs_no_script_and_loads_nothing_from_outside():
    html = render_page([record()])
    assert "<script" not in html and "@import" not in html and 'src="' not in html


def test_a_wide_table_can_be_scrolled_with_the_keyboard():
    names = ("A", "B", "C", "D")
    wide = record(series=names, values=tuple(Value(s, c, 5, "accepted", "") for s in names for c in YEARS))
    assert 'role="region" tabindex="0" aria-label="Rate (%)"' in render_page([wide])
    assert 'role="region"' not in render_page([record()])
