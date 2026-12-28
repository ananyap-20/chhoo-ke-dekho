from dataclasses import replace

import pytest

from chhoo.schema import Axis, GraphRecord, Value
from chhoo.site import MISSING_TEXT, render_page
from chhoo.summary import key_facts, summary_sentence

YEARS = ("1981", "1991", "2001", "2011")
TICKS = tuple(range(0, 91, 10))  # tolerance 1.8, so two values must differ by more than 3.6


def graph(rows, categories=YEARS, graph_type="bar", ticks=TICKS):
    """None in a row means: this value could not be checked."""
    values = tuple(
        Value(s, c, None, "not_reliable", "The bar top is covered.") if v is None
        else Value(s, c, v, "accepted", "") for s, row in rows.items() for c, v in zip(categories, row))
    return GraphRecord("g", "https://example.org/a.pdf", 1, graph_type, "Literacy", Axis("Census year"),
                       Axis("Literacy rate", "%", ticks), tuple(rows), categories, values, "checked", "", False)


def facts(*args, **kwargs):
    return " ".join(key_facts(graph(*args, **kwargs)))


def test_all_facts_are_given_when_every_value_is_checked():
    text = facts({"Boys": (47, 58, 71, 77)})
    assert "Highest: 2011, about 77 %." in text
    assert "Lowest: 1981, about 47 %." in text
    assert "rises at every step" in text


def test_a_missing_value_hides_highest_lowest_and_trend():
    text = facts({"Girls": (23, 31, None, 62)})
    assert "could not be checked" in text
    for claim in ("Highest:", "Lowest:", "rises", "falls", "up and down", "62", "23"):
        assert claim not in text


def test_a_missing_value_in_one_series_does_not_hide_facts_of_the_other():
    boys, girls = key_facts(graph({"Boys": (47, 58, 71, 77), "Girls": (23, 31, None, 62)}))
    assert boys.startswith("Boys.") and "Highest: 2011" in boys
    assert girls.startswith("Girls.") and "Highest" not in girls


def test_values_too_close_to_tell_apart_are_not_ranked():
    text = facts({"Boys": (20, 40, 76, 77)})
    assert "2001 and 2011 are too close to say which is highest" in text
    assert "Highest: 2011" not in text
    assert "rises at every step" not in text


def test_falling_and_mixed_trends():
    assert "falls at every step" in facts({"A": (80, 60, 40, 20)})
    assert "goes up and down" in facts({"A": (20, 60, 40, 80)})


def test_no_trend_for_categories_that_have_no_order():
    text = facts({"Votes": (10, 30, 50, 70)}, categories=("Cricket", "Kabaddi", "Hockey", "Chess"))
    assert "Highest: Chess" in text and "step" not in text


def test_line_graph_has_a_trend_even_with_word_categories():
    assert "rises at every step" in facts({"T": (10, 20, 30, 40)}, ("Mon", "Tue", "Wed", "Thu"), "line")


def test_facts_do_not_depend_on_the_stored_order_of_values():
    ordered = graph({"A": (20, 40, 60, 80)})
    shuffled = replace(ordered, values=tuple(ordered.values[i] for i in (2, 0, 3, 1)))
    assert key_facts(shuffled) == key_facts(ordered)


def test_no_facts_without_an_axis_scale():
    text = facts({"A": (80, 60, 40, 20)}, ticks=())
    assert "Highest" not in text and "falls" not in text


@pytest.mark.parametrize("row, expected", [
    ((23, 31, 46, 62), "all 4 values were checked."),
    ((23, 31, None, 62), "1 of 4 values could not be checked."),
    ((None,) * 4, "none of the 4 values could be checked."),
])
def test_summary_says_how_many_values_could_not_be_checked(row, expected):
    assert expected in summary_sentence(graph({"Girls": row}))


def printed_graph(rows, categories=YEARS, ticks=()):
    record = graph(rows, categories, ticks=ticks)
    return replace(record, values=tuple(
        v if v.value is None else Value(v.series, v.category, v.value, "printed", "printed on the graph, not measured")
        for v in record.values))


def test_printed_numbers_are_exact_and_never_called_checked_or_about():
    record = printed_graph({"Girls": (23, 31, 46, 46.5)})
    text = " ".join(key_facts(record)) + summary_sentence(record)
    assert "Highest: 2011, 46.5 %." in text and "rises at every step" in text
    assert "all 4 values are printed on the graph, not measured" in text
    assert "about" not in text and "checked" not in text


def test_equal_printed_numbers_share_the_first_place():
    assert "Highest: 1991 and 2011, 50 %." in " ".join(key_facts(printed_graph({"A": (20, 50, 30, 50)})))


def test_summary_counts_checked_printed_and_missing_values_apart():
    first = printed_graph({"A": (20, 50, None, 50)}, ticks=TICKS)
    mixed = replace(first, values=(Value("A", "1981", 20, "accepted", ""), *first.values[1:]))
    text = summary_sentence(mixed)
    assert "1 was checked, 2 are printed on the graph, not measured, and 1 could not be checked" in text


def test_the_summary_is_one_sentence_and_names_the_series_and_the_range():
    text = summary_sentence(graph({"Boys": (47, 58, 71, 77), "Girls": (23, 31, 46, 62)}))
    assert text == ("This bar graph shows Literacy for Boys and Girls, from 1981 to 2011, "
                    "and all 8 values were checked.")


def test_missing_value_is_never_silent_on_the_page():
    html = render_page([graph({"Girls": (23, 31, None, 62)})])
    assert html.count(f"<td>{MISSING_TEXT}</td>") == 1
    assert MISSING_TEXT == "Could not be checked. Ask a teacher."
    assert "The bar top is covered." in html and "about 62" in html
    assert html.index("1 of 4 values") < html.index("<table>")
