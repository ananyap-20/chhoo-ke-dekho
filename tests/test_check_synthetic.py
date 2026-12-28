import random
from dataclasses import replace

import pytest

from check_synthetic import count_printed, count_random, measure, random_spec, truth_of, wrong_answers
from chhoo.parsing import WholeReading
from chhoo.schema import Axis
from chhoo.summary import TOLERANCE_FRACTION
from chhoo.synthetic import SPECS, Style


def test_wrong_answers_are_really_wrong_except_an_ink_edge():
    rng = random.Random(5)
    for number in range(20):
        spec = random_spec(rng, number)
        limit = TOLERANCE_FRACTION * (spec.ticks[-1] - spec.ticks[0])
        for key, answers in wrong_answers(spec, rng).items():
            assert all(abs(answer - truth_of(spec)[key]) > limit for answer in answers[:6])


@pytest.mark.parametrize("outline", [True, False])
@pytest.mark.parametrize("tilt", [0, 1.5, -2.5])
def test_the_real_measuring_error_is_never_larger_than_the_claimed_error(outline, tilt, read_text):
    style = Style(outline=outline, font_size=12, inches=(5, 3.5))
    spec = replace(SPECS[7], kinds=("blurred",), tilt=tilt, style=style)
    whole = WholeReading("bar", "", Axis(), Axis("", "", spec.ticks), tuple(spec.values), spec.categories, {})
    measured, _ = measure(spec, whole, read_text)
    found = {key: m for key, m in measured.items() if m.value is not None}
    assert len(found) >= 4
    assert all(abs(m.value - truth_of(spec)[key]) <= m.error for key, m in found.items())


def test_no_wrong_answer_is_shown_on_a_few_random_graphs(read_text):
    counts, _ = count_random(6, 7, read_text)
    assert not any("wrong answer SHOWN" in name for name in counts)
    assert any("correct answer shown" in name for name in counts)


def test_random_printed_numbers_are_shown_and_never_at_the_wrong_bar(read_text):
    counts, _ = count_printed(6, 3, read_text)
    assert counts["wrong number SHOWN"] == 0 and counts["wrong answers tried"] > 100
    assert counts["printed number at the right bar shown"] >= 10
