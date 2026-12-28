"""Run the graph-finding cell with a fake GPU and fake models. MOCK, for tests only."""
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import graph_test
from chhoo import finder
from chhoo.finder import Picture, tidy
from chhoo.patram_reader import MODEL_ID, REVISION

CELL = Path("kaggle/find_graphs_cell.py")
SECRET = "hf_FAKE_TOKEN_FOR_TEST"
PLAN = json.loads(graph_test.PAGES.read_text(encoding="utf-8"))
RAW = [((100, 200, 700, 600), 0.9, 6), ((110, 210, 690, 590), 0.5, 6), ((100, 700, 700, 900), 0.8, 8), ((0, 0, 9, 9), 0.9, 6),
       ((100, 1000, 700, 1300), 0.7, 6)]


class Moves:
    def to(self, *_, **__):
        return self

    def eval(self):
        return self


class FakeHeron(Moves):
    config = types.SimpleNamespace(id2label={6: "picture", 8: "table"})

    def __call__(self, **_):
        return None


class HeronInputs(dict, Moves):
    pass


class FakeHeronReader:
    def __call__(self, **_):
        return HeronInputs()

    def post_process_object_detection(self, *_, **__):
        boxes, scores, labels = zip(*RAW)
        return [{"boxes": np.array(boxes, float), "scores": np.array(scores), "labels": np.array(labels)}]


class FakePatram(Moves):
    device, calls = "cuda:0", 0

    def generate(self, **_):
        FakePatram.calls += 1
        return np.array([[1, 2, 3, 9]])


class FakeProcessor:
    @classmethod
    def from_pretrained(cls, *_, **__):
        return cls()

    def apply_chat_template(self, messages, **_):
        assert isinstance(messages[0]["content"][0]["image"], Image.Image)
        return HeronInputs(input_ids=np.array([[1, 2, 3]]))

    def decode(self, new, **_):
        assert list(new) == [9]
        return "Bar." if FakePatram.calls % 2 else "other"


def loads(thing):
    return types.SimpleNamespace(from_pretrained=lambda *_, **__: thing)


def fake_modules(gpus):
    context = type("NoGrad", (), {"__enter__": lambda s: s, "__exit__": lambda *_: None})
    cuda = types.SimpleNamespace(device_count=lambda: gpus, get_device_name=lambda _: "FAKE GPU",
                                 max_memory_allocated=lambda _: 8 * 1024**3, empty_cache=lambda: None)
    return {
        "torch": types.SimpleNamespace(cuda=cuda, bfloat16="bf16", inference_mode=context, tensor=list),
        "transformers": types.SimpleNamespace(AutoModelForImageTextToText=loads(FakePatram()),
                                              RTDetrImageProcessor=loads(FakeHeronReader()),
                                              RTDetrV2ForObjectDetection=loads(FakeHeron())),
        "transformers.dynamic_module_utils": types.SimpleNamespace(
            get_class_from_dynamic_module=lambda *_, **__: FakeProcessor),
        "huggingface_hub": types.SimpleNamespace(snapshot_download=lambda *_, **__: "x"),
        "kaggle_secrets": types.SimpleNamespace(
            UserSecretsClient=lambda: types.SimpleNamespace(get_secret=lambda _: SECRET)),
    }


@pytest.fixture(scope="module")
def big_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdf") / "report.pdf"
    page = Image.new("RGB", (300, 400), "white")
    page.save(path, save_all=True, append_images=[page] * 191, resolution=36)
    return path


def run_cell(folder, pdf, gpus=2, change=("", "")):
    patch = pytest.MonkeyPatch()
    for name, module in fake_modules(gpus).items():
        patch.setitem(sys.modules, name, module)
    patch.setattr(subprocess, "run", lambda *_, **__: None)
    source = CELL.read_text(encoding="utf-8").replace("/kaggle/", f"{folder.as_posix()}/")
    source = source.replace(*change)
    for document in PLAN["documents"].values():
        source = source.replace(document["sha256"], hashlib.sha256(pdf.read_bytes()).hexdigest())
    for part in ("working", "input"):
        (folder / part).mkdir(exist_ok=True)
    (folder / "input" / "uploaded.pdf").write_bytes(pdf.read_bytes())
    printed = []
    try:
        exec(compile(source, str(CELL), "exec"), {"print": lambda *a: printed.append(" ".join(map(str, a)))})
    finally:
        patch.undo()
    return "\n".join(printed)


@pytest.fixture(scope="module")
def run(tmp_path_factory, big_pdf):
    folder = tmp_path_factory.mktemp("kaggle")
    printed = run_cell(folder, big_pdf)
    calls = FakePatram.calls
    printed += run_cell(folder, big_pdf)  # a second run must not ask again
    text = (folder / "working" / "graph_areas.jsonl").read_text()
    return types.SimpleNamespace(folder=folder, pdf=big_pdf, printed=printed, calls=calls, total=FakePatram.calls, text=text,
                                 rows=[json.loads(line) for line in text.splitlines()])


def test_cell_matches_the_repo_settings_and_page_list():
    source = CELL.read_text(encoding="utf-8")
    for text in (MODEL_ID, REVISION, finder.HERON_ID, finder.HERON_REVISION, finder.KIND_PROMPT,
                 f"= {finder.MIN_SCORE}, {finder.STRONG_SCORE}, {finder.MIN_SIDE}, {finder.MOSTLY_INSIDE}, {finder.MARGIN}, {finder.TOP_MARGIN}",
                 *(d["sha256"] for d in PLAN["documents"].values())):
        assert text in source


def test_cell_covers_every_page_once_and_never_asks_twice(run):
    assert {r["page"] for r in run.rows} == set(graph_test.page_groups(PLAN))
    assert len(run.rows) == 38 and run.calls == run.total == 2 * 38


def test_cell_finds_the_same_areas_as_the_repo(run):
    size = tuple(run.rows[0]["size"])
    ours = tidy([Picture(box, score) for box, score, label in RAW if label == 6], size)
    assert [(tuple(a["box"]), a["score"]) for a in run.rows[0]["areas"]] == [(p.box, p.score) for p in ours]
    assert {a["kind"] for a in run.rows[0]["areas"]} == {"bar", "other"}


def test_cell_refuses_to_mix_answers_from_other_settings(run):
    with pytest.raises(SystemExit, match="other settings"):
        run_cell(run.folder, run.pdf, change=("0.02, 0.04", "0.02, 0.10"))


def test_cell_never_shows_the_token_and_prints_times(run):
    assert SECRET not in run.printed + run.text
    assert "Heron: middle time" in run.printed and "Patram: 76 questions" in run.printed


def test_cell_stops_without_two_gpus(tmp_path, big_pdf):
    with pytest.raises(SystemExit, match="T4 x2"):
        run_cell(tmp_path, big_pdf, gpus=0)


def test_test_and_tuning_pages_do_not_overlap():
    counts = [len(n) for part in ("test_with_graphs", "test_without_graphs", "tuning") for n in PLAN[part].values()]
    assert len(graph_test.page_groups(PLAN)) == sum(counts) == 38
    assert [sum(map(len, PLAN[p].values())) for p in ("test_with_graphs", "test_without_graphs", "tuning")] == [20, 10, 8]


def test_the_labelling_page_is_made_without_the_kaggle_file(tmp_path, monkeypatch, big_pdf):
    sha = hashlib.sha256(big_pdf.read_bytes()).hexdigest()
    plan = {"documents": {"d": {"title": "T", "url": big_pdf.as_uri(), "sha256": sha}},
            "test_with_graphs": {"d": [2]}, "test_without_graphs": {"d": []}, "tuning": {"d": [5]}}
    for name, value in (("PAGES", tmp_path / "plan.json"), ("PDF_FOLDER", tmp_path / "pdf"), ("OUTPUT", tmp_path / "o" / "i.html")):
        monkeypatch.setattr(graph_test, name, value)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    graph_test.main()
    html = (tmp_path / "o" / "i.html").read_text(encoding="utf-8")
    assert "d-p002" in html and "d-p005" not in html  # tuning pages need no labels
    (tmp_path / "pdf" / "d.pdf").write_bytes(b"broken")
    with pytest.raises(SystemExit, match="exact file"):
        graph_test.main()
