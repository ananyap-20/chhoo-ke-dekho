import json

import pytest

from chhoo.parsing import ReadingError, parse_number, parse_whole


def whole(**changes):
    base = {
        "graph_type": "bar",
        "title": "Rain",
        "x_axis": {"label": "Month", "unit": ""},
        "y_axis": {"label": "Rain", "unit": "mm", "ticks": [0, 10, 20]},
        "series": ["Rain"],
        "categories": ["Jan", "Feb"],
        "values": {"Rain": [10, 20]},
    }
    return json.dumps({**base, **changes})


@pytest.mark.parametrize("raw, expected", [
    ("40", 40), (" 40.5. ", 40.5), ("-3", -3), ("\u22123", -3), ("1,200", 1200),
    ("1,20,000", 120000), ("40 MM", 40), ("40 mm", 40), (7, 7),
])
def test_clear_numbers_are_read(raw, expected):
    assert parse_number(raw, unit="mm") == expected


@pytest.mark.parametrize("raw", [
    "unclear", "I don't know", "", None, "about 40", "40 or 45", "40-45", "1,5",
    "40 million", "40 kg", "50%", "9" * 400, 10**400, True, float("nan"), float("inf"), [40],
])
def test_doubtful_answers_are_never_turned_into_numbers(raw):
    assert parse_number(raw, unit="mm") is None


def test_whole_reading_is_parsed_even_inside_a_code_fence():
    reading = parse_whole("```json\n" + whole() + "\n```")
    assert reading.categories == ("Jan", "Feb")
    assert reading.values == {("Rain", "Jan"): 10, ("Rain", "Feb"): 20}
    assert reading.y_axis.ticks == (0, 10, 20)


def test_unclear_value_inside_whole_reading_becomes_none():
    assert parse_whole(whole(values={"Rain": [10, "unclear"]})).values[("Rain", "Feb")] is None


@pytest.mark.parametrize("raw", [
    "sorry", "{bad json}", "[]",
    whole(graph_type="pie"),
    whole(categories=[]),
    whole(categories=["Jan", "Jan"]),
    whole(values={"Rain": [10]}),
    whole(values={"Other": [10, 20]}),
    whole(values=[10, 20]),
    whole(series=[]),
    whole(series="Rain"),
    None,
    '{"a": ' + "[" * 100_000,
    '{"a": ' + "[" * 100_000 + "}",
    '{"a": ' + "9" * 5000 + "}",
    whole(title="\ud800"),
    whole().replace('"values": {', '"values": {"Rain": [1, 2], '),
])
def test_bad_whole_reading_is_rejected(raw):
    with pytest.raises(ReadingError):
        parse_whole(raw)


def test_percent_is_accepted_when_the_axis_is_in_percent():
    assert parse_number("40%", unit="%") == 40
    assert parse_number("40%", unit="") == 40
