import json

import numpy as np
import pytest
from PIL import Image

from chhoo.synthetic import SPECS


def test_there_are_at_least_12_graphs_with_every_required_kind():
    assert len(SPECS) >= 12
    kinds = {kind for spec in SPECS for kind in spec.kinds}
    assert {"labelled", "unlabelled", "line", "double-bar", "tilted", "blurred", "ink"} <= kinds


def test_every_graph_has_an_image_and_known_values(synthetic):
    folder, truth = synthetic
    assert len(truth["graphs"]) == len(SPECS)
    for graph_id, graph in truth["graphs"].items():
        assert (folder / f"{graph_id}.png").exists()
        for name in graph["series"]:
            assert len(graph["values"][name]) == len(graph["categories"])


def test_truth_file_says_the_data_is_invented(synthetic):
    folder, _ = synthetic
    assert "SYNTHETIC" in json.loads((folder / "truth.json").read_text(encoding="utf-8"))["note"]


def test_ink_graphs_say_which_bar_is_hidden(synthetic):
    hidden = {i: g["unreadable"] for i, g in synthetic[1]["graphs"].items() if g["unreadable"]}
    assert hidden == {
        "synthetic-p014-g1": [["Books read", "Thu"]],
        "synthetic-p018-g1": [["Girls", "2001"]],
        "synthetic-p019-g1": [["Girls", "2001"]],
    }


@pytest.mark.parametrize("number", [14, 18])
def test_black_ink_is_really_drawn(synthetic, number):
    pixels = np.asarray(Image.open(synthetic[0] / f"synthetic-p{number:03d}-g1.png").convert("L"))
    # A solid ink blob gives long runs of near-black pixels; text and axis lines do not.
    assert (pixels < 40).sum(axis=0).max() > 100


def test_ink_hides_the_true_bar_top():
    for spec in SPECS:
        if spec.ink:
            top = spec.values[spec.ink.series][spec.categories.index(spec.ink.category)]
            assert spec.ink.low < top < spec.ink.high


def test_same_colour_ink_changes_the_picture_but_adds_no_black(synthetic):
    folder, _ = synthetic
    clean, inked = (np.asarray(Image.open(folder / f"synthetic-p{n:03d}-g1.png").convert("L")).astype(int)
                    for n in (15, 19))
    assert (clean != inked).sum() > 1000
    assert (inked < 40).sum() <= (clean < 40).sum()


def test_damaged_literacy_graph_matches_the_real_test_case():
    damaged = SPECS[17]
    assert damaged.values == {"Boys": (47, 58, 71, 77), "Girls": (23, 31, 46, 62)}
    assert (damaged.tilt, damaged.ticks) == (2, tuple(range(0, 91, 10)))
    assert {"tilted", "blurred", "ink"} <= set(damaged.kinds)


def test_values_lie_inside_the_axis_range():
    for spec in SPECS:
        for row in spec.values.values():
            assert all(min(spec.ticks) <= value <= max(spec.ticks) for value in row)


def test_every_visible_bar_top_can_be_seen_on_the_clean_literacy_graph(synthetic):
    # The legend once covered the top of the Boys 2011 bar.
    pixels = np.asarray(Image.open(synthetic[0] / "synthetic-p015-g1.png").convert("RGB")).astype(int)
    blue = np.abs(pixels - (0x44, 0x77, 0xAA)).sum(axis=2) < 30
    tallest = blue[:, pixels.shape[1] // 2:].any(axis=0)
    first_blue_row = np.argmax(blue[:, pixels.shape[1] // 2:], axis=0)[tallest]
    # In the right half, blue starts only at two heights: the tops of 2001 and 2011.
    assert len(np.unique(first_blue_row)) <= 4
    assert (first_blue_row == first_blue_row.min()).sum() > 60
