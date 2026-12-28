import numpy as np
import pytest
from PIL import Image

from chhoo.straighten import estimate_tilt, rotate, straighten
from chhoo.synthetic import SPECS

MAX_ERROR_DEGREES = 0.25


def longest_dark_row(image):
    return (np.asarray(image.convert("L")) < 110).sum(axis=1).max()


@pytest.mark.parametrize("number", range(1, len(SPECS) + 1))
def test_tilt_is_measured_on_every_synthetic_graph(synthetic, number):
    folder, _ = synthetic
    image = Image.open(folder / f"synthetic-p{number:03d}-g1.png")
    assert estimate_tilt(image) == pytest.approx(SPECS[number - 1].tilt, abs=MAX_ERROR_DEGREES)


@pytest.mark.parametrize("angle", [-6, -2, -0.5, 1, 2, 5])
def test_known_tilts_are_removed(synthetic, angle):
    clean = Image.open(synthetic[0] / "synthetic-p015-g1.png")
    fixed, measured = straighten(rotate(clean, angle))
    assert measured == pytest.approx(angle, abs=MAX_ERROR_DEGREES)
    assert estimate_tilt(fixed) == pytest.approx(0, abs=MAX_ERROR_DEGREES)


def test_straightening_makes_the_axis_line_flat_again(synthetic):
    # Independent of estimate_tilt: a flat axis fills one pixel row, a tilted one does not.
    tilted = Image.open(synthetic[0] / "synthetic-p016-g1.png")
    fixed, _ = straighten(tilted)
    assert longest_dark_row(fixed) > 1.5 * longest_dark_row(tilted)


def test_a_picture_without_straight_axes_is_left_alone():
    blank = Image.new("RGB", (600, 400), "white")
    image, tilt = straighten(blank)
    assert tilt is None and image is blank


def test_axes_that_disagree_give_no_answer():
    pixels = np.full((500, 500, 3), 255, np.uint8)
    pixels[400:403, 50:450] = 0  # flat bottom axis
    for y in range(50, 400):  # left axis leaning by about 6 degrees
        x = 50 + round((400 - y) * 0.105)
        pixels[y, x:x + 3] = 0
    assert estimate_tilt(Image.fromarray(pixels)) is None
