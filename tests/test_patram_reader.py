import json

import pytest
from PIL import Image

from chhoo.finder import KIND_PROMPT, Picture
from chhoo.parsing import parse_number
from chhoo.patram_reader import ABSTAIN_ENDING, JSON_PROMPT, PatramReader, direct_prompt
from chhoo.pipeline import areas_path, build_records, load_readings, read_pdf
from chhoo.synthetic import SPECS, make_synthetic

ANSWER = json.dumps({
    "graph_type": "bar", "title": "T", "x_axis": {"label": "x"}, "y_axis": {"label": "y", "ticks": [0, 5]},
    "series": ["S"], "categories": ["a", "b"], "values": {"S": [1, "unclear"]}})


class FakeModel:
    """Stands in for the GPU model. MOCK, for tests only."""
    asked = ()

    def __call__(self, image, prompt, max_new_tokens):
        self.asked = (*self.asked, (image.size, prompt))
        return ANSWER if prompt == JSON_PROMPT else "I don't know"


def test_reader_crops_the_marked_box_and_asks_one_json_question(small_pdf, tmp_path):
    model = FakeModel()
    reader = PatramReader(model, lambda _: [], {"gpu": "test"}, {"synthetic-p002": [(100, 200, 500, 600)]})
    rows = read_pdf(small_pdf, "link", reader, tmp_path / "r.jsonl")

    assert model.asked == (((400, 400), JSON_PROMPT), ((400, 400), direct_prompt("S", "b")))
    assert (rows[0]["is_mock"], rows[0]["reader"], rows[0]["gpu"]) == (False, "patram-1.5-7b", "test")
    assert [v.status for v in build_records(rows)[0].values] == ["not_checked", "not_reliable"]


def test_prompts_contain_no_numbers_that_could_leak_into_an_answer():
    assert not any(character.isdigit() for character in JSON_PROMPT + ABSTAIN_ENDING)


def test_patram_style_uncertain_answers_never_become_numbers():
    for raw in ("I don't know", "<heavy_blur>37</heavy_blur>", "roughly 58% (about 57-58%)"):
        assert parse_number(raw, "%") is None


def test_patram_sorts_the_found_pictures_and_only_bar_and_line_go_on():
    kinds = {(120, 120): "bar", (140, 140): "other", (160, 160): "line", (180, 180): "unsure"}
    asked = []

    def ask(image, prompt, _):
        asked.append(prompt)
        return kinds[image.size]

    pictures = [Picture((0, 0, side, side), 0.9) for side in (120, 140, 160, 180)]
    reader = PatramReader(ask, lambda _: pictures, {})
    areas = reader.find_areas(Image.new("RGB", (999, 999)), "x-p001")
    assert [(area["kind"], area["raw"]) for area in areas] == [
        ("bar", "bar"), ("other", "other"), ("line", "line"), ("unclear", "unsure")]
    assert asked == [KIND_PROMPT] * 4


def test_rejected_areas_are_saved_and_never_asked_about_again(small_pdf, tmp_path):
    asked = []

    def ask(image, prompt, _):
        if prompt == KIND_PROMPT:
            asked.append(image.size)
            return "bar" if image.size == (120, 120) else "other"
        return ANSWER

    reader = PatramReader(ask, lambda _: [Picture((0, 0, side, side), 0.9) for side in (120, 140)], {})
    out = tmp_path / "r.jsonl"
    rows = read_pdf(small_pdf, "link", reader, out)
    assert read_pdf(small_pdf, "link", reader, out) == rows
    assert len(rows) == 6 and len(asked) == 12
    assert [area["kind"] for area in load_readings(areas_path(out))[0]["areas"]] == ["bar", "other"]


@pytest.mark.parametrize("switch", [False, True])
def test_straightening_before_patram_is_a_switch(tmp_path, switch):
    make_synthetic(tmp_path, SPECS[9:10])  # tilted by 3 degrees
    box = (140, 300, 1130, 1000)
    model = FakeModel()
    reader = PatramReader(model, None, {}, {"synthetic-p001": [box]})
    rows = read_pdf(tmp_path / "synthetic.pdf", "link", reader, tmp_path / "r.jsonl", straighten_first=switch)
    assert (model.asked[0][0] != (990, 700)) == rows[0]["straightened"] == switch
    with pytest.raises(ValueError, match="straightening"):
        read_pdf(tmp_path / "synthetic.pdf", "link", reader, tmp_path / "r.jsonl", straighten_first=not switch)


def test_hand_marked_boxes_replace_the_search_and_cost_no_question():
    def never(*_):
        raise AssertionError("must not be called")
    reader = PatramReader(never, never, {}, {"x-p001": [(1, 2, 3, 4)], "x-p002": []})
    assert [area["box"] for area in reader.marked_areas("x-p001")] == [[1, 2, 3, 4]]
    assert reader.marked_areas("x-p002") == [] and reader.marked_areas("x-p003") is None


def test_a_new_hand_marked_box_is_not_silently_ignored_on_old_readings(small_pdf, tmp_path):
    def read(box):
        reader = PatramReader(FakeModel(), lambda _: [], {}, {"synthetic-p002": [box]})
        return read_pdf(small_pdf, "link", reader, tmp_path / "r.jsonl")
    assert len(read((100, 200, 500, 600))) == len(read((100, 200, 500, 600))) == 1
    with pytest.raises(ValueError, match="another box"):
        read((150, 200, 500, 600))


def test_direct_questions_let_patram_say_it_does_not_know():
    from chhoo.parsing import parse_number
    from chhoo.patram_reader import ABSTAIN_ENDING, direct_prompt
    assert direct_prompt("Girls", "2001").endswith(ABSTAIN_ENDING)
    for raw in ('{"Girls for 2001": "<illegible_complete></illegible_complete>"}', "I don't know", "<illegible>"):
        assert parse_number(raw) is None


def test_the_gpu_run_straightens_first():
    from chhoo import gpu_run
    assert gpu_run.STRAIGHTEN is True
