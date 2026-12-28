import pytest
from PIL import Image

from chhoo.finder import KIND_PROMPT, Picture, add_margin, parse_kind, tidy


def boxes(*items, size=(1000, 1000)):
    return [p.box for p in tidy([Picture(b, 0.9) for b in items], size)]


@pytest.mark.parametrize("raw, kind", [
    ("bar", "bar"), ("Line.", "line"), ("**Bar graph**", "bar"), ("other", "other"), ("Bars", "bar"), ("lines", "line"), ("It is a bar chart", "bar"),
    ("bar and line", "unclear"), ("bar, line or other", "unclear"), ("", "unclear"), ("I don't know", "unclear"),
    ("pie", "unclear"), ("barometer", "unclear"), ("not a bar graph", "unclear"),
])
def test_only_a_clear_answer_becomes_a_kind(raw, kind):
    assert parse_kind(raw) == kind


def test_margin_is_added_but_stays_on_the_page():
    assert add_margin((100, 100, 200, 200), (1000, 1000)) == (80, 60, 220, 220)
    assert add_margin((5, 5, 995, 995), (1000, 1000)) == (0, 0, 1000, 1000)


def test_box_repeated_inside_another_is_dropped():
    assert boxes((100, 100, 500, 500), (110, 110, 480, 480)) == [(80, 60, 520, 520)]


def test_a_big_box_around_two_graphs_is_dropped_and_the_two_are_kept():
    found = boxes((100, 100, 900, 500), (110, 110, 480, 480), (520, 110, 880, 480))
    assert len(found) == 2 and all(right - left < 500 for left, _, right, _ in found)


def test_weak_pieces_inside_a_graph_do_not_replace_it():
    pieces = [Picture((100, 100, 900, 700), 0.97), Picture((150, 200, 450, 600), 0.31), Picture((550, 200, 850, 600), 0.31)]
    assert [p.score for p in tidy(pieces, (1000, 1000))] == [0.97]


def test_two_near_copies_of_one_graph_inside_a_big_box_do_not_count_as_two_graphs():
    assert len(boxes((100, 100, 500, 500), (110, 110, 480, 480), (112, 112, 478, 478))) == 1


def test_areas_are_in_reading_order_and_specks_are_ignored():
    found = boxes((100, 600, 400, 900), (100, 100, 400, 400), (500, 700, 510, 710))
    assert [b[1] for b in found] == [60, 560]


def test_prompt_offers_exactly_the_three_answers():
    assert "bar, line or other" in KIND_PROMPT
