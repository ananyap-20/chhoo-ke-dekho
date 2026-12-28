"""The whole Kaggle run with fake models. MOCK, for tests only."""
import hashlib
import json
import re
import types

import pytest
from PIL import Image

from chhoo import gpu_run
from chhoo.benchmark import Question
from chhoo.finder import Picture
from chhoo.gpu_run import Models, Stopped, run

SECRET = "hf_FAKE_TOKEN_FOR_TEST"
ANSWER = json.dumps({"graph_type": "bar", "title": "T", "x_axis": {}, "y_axis": {"ticks": [0, 50, 100]}, "series": ["A"],
                     "categories": ["x", "y"], "values": {"A": [10, "unclear"]}})


class Fake:
    """Counts questions. Can stop at one question, like a closed notebook."""

    def __init__(self, stop_at=None, four_bit_works=True):
        self.asked, self.loads, self.stop_at, self.four_bit_works = [], [], stop_at, four_bit_works

    def load(self, token, four_bit=False):
        assert token == SECRET
        self.loads.append(four_bit)
        if four_bit and not self.four_bit_works:
            raise RuntimeError(f"bitsandbytes failed with {SECRET}")

        def ask(image, prompt, limit):
            assert isinstance(image, Image.Image)
            self.asked.append(prompt)
            if len(self.asked) == self.stop_at:
                raise KeyboardInterrupt
            if "one word: bar" in prompt:
                return "bar"
            return ANSWER if "Return only JSON" in prompt else "42"
        return ask, {"gpu": "FAKE", "model_revision": "r"}

    def models(self):
        return Models(load_patram=self.load, load_heron=lambda device: lambda page: [Picture((10, 10, 200, 150), 0.9)],
                      free_memory=lambda: None, peak_memory=lambda: [7.5, 7.0],
                      questions=lambda: [Question("q1", "human", "bar", Image.new("RGB", (9, 9)), "How many?", "42"),
                                         Question("q2", "augmented", "line", Image.new("RGB", (9, 9)), "How much?", "50")])


@pytest.fixture(scope="module")
def plan_and_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdf") / "d.pdf"
    page = Image.new("RGB", (300, 400), "white")
    page.save(path, save_all=True, append_images=[page] * 3, resolution=36)
    document = {"title": "T", "url": "https://example.org/d.pdf", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"documents": {"d": document}, "test_with_graphs": {"d": [1]}, "test_without_graphs": {"d": [2]}, "tuning": {"d": [4]}}, path


def go(folder, plan_and_pdf, fake, **options):
    plan, pdf = plan_and_pdf
    printed = []
    run(folder, plan, {"d": pdf}, SECRET, fake.models(), lambda image: [], say=lambda *a: printed.append(" ".join(map(str, a))), **options)
    return "\n".join(printed)


def rows(folder, name):
    return [json.loads(line) for line in (folder / name).read_text().splitlines()]


@pytest.fixture(scope="module")
def finished(tmp_path_factory, plan_and_pdf):
    folder, fake = tmp_path_factory.mktemp("work") / "r", Fake()
    printed = go(folder, plan_and_pdf, fake)
    return types.SimpleNamespace(folder=folder, fake=fake, printed=printed)


def test_every_part_is_saved(finished):
    f = finished.folder
    assert len(rows(f, "damage.jsonl")) == 11
    assert [r["page"] for r in rows(f, "readings.areas.jsonl")] == ["d-p001", "d-p002", "d-p004"]  # test pages first
    assert [r["graph_id"] for r in rows(f, "readings.jsonl")] == ["d-p001-g1", "d-p002-g1", "d-p004-g1"]
    assert len(rows(f, "synthetic_full.jsonl")) == 19 and len(rows(f, "synthetic_4bit.jsonl")) == 10
    assert [r["right"] for r in rows(f, "benchmark.jsonl")] == [True, False]
    assert {r["precision"] for r in rows(f, "loads.jsonl")} == {"full", "4-bit"}


def test_a_doubtful_value_gets_a_direct_question_and_its_time(finished):
    direct = rows(finished.folder, "readings.jsonl")[0]["direct"]
    assert [(d["series"], d["category"], d["raw"]) for d in direct] == [("A", "y", "42")] and direct[0]["seconds"] >= 0


def test_the_benchmark_questions_and_answers_are_not_copied(finished):
    saved = (finished.folder / "benchmark.jsonl").read_text()
    assert "How many" not in saved and "50" not in re.sub(r'"seconds": [\d.]+', "", saved)


def test_a_second_run_asks_nothing_and_loads_nothing(finished, plan_and_pdf):
    fake = Fake()
    go(finished.folder, plan_and_pdf, fake)
    assert fake.asked == [] and fake.loads == []


@pytest.mark.parametrize("stop_at", [1, 8, 11, 14, 18, 25, 37, 45])
def test_a_stopped_run_continues_and_never_repeats_a_saved_answer(stop_at, tmp_path, plan_and_pdf, finished):
    first = Fake(stop_at=stop_at)
    with pytest.raises(KeyboardInterrupt):
        go(tmp_path / "r", plan_and_pdf, first)
    second = Fake()
    go(tmp_path / "r", plan_and_pdf, second)
    extra = len(first.asked) + len(second.asked) - len(finished.fake.asked)
    assert 1 <= extra <= 3  # only the graph or page that was cut is asked again
    names = {path.name for path in finished.folder.glob("*.jsonl")} - {"loads.jsonl"}  # the model must be loaded again
    for name in names:
        assert len(rows(tmp_path / "r", name)) == len(rows(finished.folder, name)), name


def test_a_line_cut_in_the_middle_is_asked_again(tmp_path, plan_and_pdf):
    go(tmp_path / "r", plan_and_pdf, Fake())
    path = tmp_path / "r" / "damage.jsonl"
    path.write_text(path.read_text()[:-20])
    fake = Fake()
    go(tmp_path / "r", plan_and_pdf, fake)
    assert len(fake.asked) == 1 and len(rows(tmp_path / "r", "damage.jsonl")) == 11


def test_the_token_is_never_printed_or_saved_even_in_an_error(tmp_path, plan_and_pdf):
    printed = go(tmp_path / "r", plan_and_pdf, Fake(four_bit_works=False))
    saved = "".join(p.read_text() for p in (tmp_path / "r").rglob("*.jsonl"))
    assert SECRET not in printed + saved
    assert "bitsandbytes failed" in saved and "4-bit" in printed


def test_a_failed_4_bit_test_is_tried_again_next_time(tmp_path, plan_and_pdf):
    go(tmp_path / "r", plan_and_pdf, Fake(four_bit_works=False))
    fake = Fake()
    go(tmp_path / "r", plan_and_pdf, fake)
    assert fake.loads == [True] and len(rows(tmp_path / "r", "synthetic_4bit.jsonl")) == 10


def test_results_of_other_settings_are_refused(finished, plan_and_pdf, monkeypatch):
    monkeypatch.setattr(gpu_run, "JSON_PROMPT", "another question")
    with pytest.raises(SystemExit, match="other settings"):
        go(finished.folder, plan_and_pdf, Fake())


def test_the_run_stops_cleanly_before_kaggle_closes_the_session(tmp_path, plan_and_pdf):
    with pytest.raises(Stopped, match="Run the cell again"):
        go(tmp_path / "r", plan_and_pdf, Fake(), hours=0)


def test_areas_from_the_older_cell_are_used_again(tmp_path, plan_and_pdf):
    folder = tmp_path / "r"
    folder.mkdir()
    old = {"page": "d-p001", "size": [625, 833], "areas": [{"box": [1, 2, 300, 400], "score": 0.8, "kind": "line", "raw": "line", "seconds": 3}],
           "heron_seconds": 0.2, "gpu": "G", "patram": gpu_run.REVISION, "heron": gpu_run.HERON_REVISION,
           "prompt": gpu_run.KIND_PROMPT, "settings": list(gpu_run.FINDER_SETTINGS)}
    (folder / "graph_areas.jsonl").write_text(json.dumps(old) + "\n")
    go(folder, plan_and_pdf, Fake())
    assert rows(folder, "readings.areas.jsonl")[0]["areas"][0]["box"] == [1, 2, 300, 400]


def test_one_graph_that_breaks_does_not_stop_the_run(tmp_path, plan_and_pdf, monkeypatch):
    real, calls = gpu_run.read_graph, []

    def sometimes(*args, **options):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return real(*args, **options)
    monkeypatch.setattr(gpu_run, "read_graph", sometimes)
    printed = go(tmp_path / "r", plan_and_pdf, Fake())
    assert "will be tried again" in printed and len(rows(tmp_path / "r", "readings.jsonl")) == 2


def test_a_model_that_cannot_be_loaded_stops_the_run_at_once_without_the_token(tmp_path, plan_and_pdf):
    class Refused(Fake):
        def load(self, token, four_bit=False):
            self.loads.append(1)
            raise OSError(f"401 for {token}")
    fake = Refused()
    with pytest.raises(SystemExit) as stopped:
        go(tmp_path / "r", plan_and_pdf, fake)
    assert "401" in str(stopped.value) and SECRET not in str(stopped.value) and len(fake.loads) == 1
