import io
import json
import zipfile

import pytest
from PIL import Image

from chhoo.benchmark import FOLDER, choose, is_right


@pytest.mark.parametrize("raw, label, right", [
    ("14", "14", True), ("14.0", "14", True), ("14.6", "14", True), ("15", "14", False), ("62%", "62", True), ("1,200", "1200", True),
    ("Yes.", "Yes", True), ("no", "No", True), ("Male", "Female", False), ("0", "0", True), ("0.1", "0", False),
    ("The answer is 14", "14", False), ("", "14", False), ("2015", "2016", True)])
def test_the_public_five_percent_rule(raw, label, right):
    assert is_right(raw, label) is right


def fake_archive():
    picture = io.BytesIO()
    Image.new("RGB", (20, 10)).save(picture, "PNG")
    kinds, saved = ("v_bar", "pie", "line", "h_bar"), io.BytesIO()
    with zipfile.ZipFile(saved, "w") as archive:
        for part in ("human", "augmented"):
            questions = [{"imgname": f"{part}{i}.png", "query": f"q{i}", "label": str(i)} for i in range(40)]
            archive.writestr(f"{FOLDER}/test_{part}.json", json.dumps(questions))
            for i in range(40):
                archive.writestr(f"{FOLDER}/annotations/{part}{i}.json", json.dumps({"type": kinds[i % 4]}))
                archive.writestr(f"{FOLDER}/png/{part}{i}.png", picture.getvalue())
    return zipfile.ZipFile(saved)


def test_the_same_seed_gives_the_same_bar_and_line_questions():
    one, two = choose(fake_archive(), 10, seed=7), choose(fake_archive(), 10, seed=7)
    assert [q.id for q in one] == [q.id for q in two] != [q.id for q in choose(fake_archive(), 10, seed=8)]
    assert len(one) == 10 and {q.kind for q in one} <= {"bar", "line"}
    assert [q.part for q in one].count("human") == 5 and one[0].image.size == (20, 10)
