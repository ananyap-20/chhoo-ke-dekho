"""Run the whole Kaggle cell with a fake GPU and fake model, to catch mistakes before using GPU time."""
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chhoo.patram_reader import ABSTAIN_ENDING, JSON_PROMPT, MODEL_ID, REVISION, direct_prompt
from chhoo.straighten import estimate_tilt
from chhoo.synthetic import SPECS, draw_graph

CELL = Path("kaggle/stage2_cell.py")
SECRET = "hf_FAKE_TOKEN_FOR_TEST"
TRUE = {"Boys": [47, 58, 71, 77], "Girls": [23, 31, 46, 62]}


class FakeModel:
    device, calls = "cuda:0", 0

    def eval(self):
        return self

    def generate(self, **_):
        FakeModel.calls += 1
        return np.array([[1, 2, 3, 9, 9]])  # three prompt tokens, then two new ones


class FakeProcessor:
    prompt = ""

    @classmethod
    def from_pretrained(cls, *_, **__):
        return cls()

    def apply_chat_template(self, messages, **_):
        image, text = messages[0]["content"]
        assert isinstance(image["image"], Image.Image)
        self.prompt = text["text"]
        return types.SimpleNamespace(to=lambda _: {"input_ids": np.array([[1, 2, 3]])})

    def decode(self, new_tokens, **_):
        assert list(new_tokens) == [9, 9]  # the prompt itself must not be decoded
        if "JSON" not in self.prompt:
            return "roughly 58%"
        # Years in reverse order, other letter case, and numbers as text: the table must still be right.
        return "```json\n" + json.dumps({"series": ["boys", "GIRLS"], "categories": ["2011", "2001", "1991", "1981"],
                                         "values": {"boys": ["77%", 71, 58, 47], "GIRLS": [62, "unclear", 31, 22]}}) + "\n```"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("kaggle")
    (folder / "readings.jsonl").write_text('{"old": "file from an earlier test"}\n')
    patch = pytest.MonkeyPatch()
    context = type("NoGrad", (), {"__enter__": lambda s: s, "__exit__": lambda *_: None})
    cuda = types.SimpleNamespace(device_count=lambda: 2, get_device_name=lambda _: "FAKE GPU",
                                 max_memory_allocated=lambda _: 8 * 1024**3, OutOfMemoryError=MemoryError,
                                 empty_cache=lambda: None)
    loader = types.SimpleNamespace(from_pretrained=lambda *_, **__: FakeModel())
    modules = {
        "torch": types.SimpleNamespace(cuda=cuda, bfloat16="bf16", inference_mode=context, __version__="fake"),
        "transformers": types.SimpleNamespace(AutoModelForImageTextToText=loader, __version__="fake"),
        "transformers.dynamic_module_utils": types.SimpleNamespace(
            get_class_from_dynamic_module=lambda *_, **__: FakeProcessor),
        "huggingface_hub": types.SimpleNamespace(snapshot_download=lambda *_, **__: "x"),
        "kaggle_secrets": types.SimpleNamespace(
            UserSecretsClient=lambda: types.SimpleNamespace(get_secret=lambda _: SECRET)),
    }
    for name, module in modules.items():
        patch.setitem(sys.modules, name, module)
    patch.setattr(subprocess, "run", lambda *_, **__: None)
    printed = []
    source = CELL.read_text(encoding="utf-8").replace("/kaggle/working", folder.as_posix())
    scope = {"print": lambda *a, **_: printed.append(" ".join(map(str, a)))}
    exec(compile(source, str(CELL), "exec"), scope)
    first_calls = FakeModel.calls
    exec(compile(source, str(CELL), "exec"), scope)  # running the cell again must not ask again
    yield types.SimpleNamespace(folder=folder / "stage2", printed="\n".join(printed), first=first_calls, total=FakeModel.calls,
                                images=scope["IMAGES"])
    patch.undo()


def test_cell_is_short_and_uses_the_same_model_and_prompts_as_the_repo():
    source = CELL.read_text(encoding="utf-8")
    assert len(source.splitlines()) < 150
    assert JSON_PROMPT in source and ABSTAIN_ENDING in source
    assert MODEL_ID in source and REVISION in source


def test_cell_table_matches_values_by_name_not_by_position(run):
    assert "| Boys | [47, 58, 71, 77] | [47, 58, 71, '77%'] | [0, 0, 0, 0] |" in run.printed
    assert "| Girls | [23, 31, 46, 62] | [22, 31, 'unclear', 62] | [-1, 0, 'none', 0] |" in run.printed


def test_cell_stops_before_the_download_without_two_gpus(run, monkeypatch):
    monkeypatch.setattr(sys.modules["torch"].cuda, "device_count", lambda: 0)
    source = CELL.read_text(encoding="utf-8").replace("/kaggle/working", run.folder.as_posix())
    with pytest.raises(SystemExit, match="T4 x2"):
        exec(compile(source, str(CELL), "exec"), {"print": lambda *_, **__: None})


def test_abstain_question_does_not_also_demand_a_number(run):
    rows = [json.loads(line) for line in (run.folder / "readings.jsonl").read_text().splitlines()]
    prompt, = [r["prompt"] for r in rows if r["question"] == "abstain"]
    assert prompt.endswith(ABSTAIN_ENDING) and "number only" not in prompt


def test_cell_asks_nine_questions_and_never_repeats_them(run):
    rows = [json.loads(line) for line in (run.folder / "readings.jsonl").read_text().splitlines()]
    assert run.first == run.total == len(rows) == 9
    assert [r["question"] for r in rows].count("json") == 6
    direct = [r for r in rows if r["question"] == "direct"]
    assert [r["image"] for r in direct] == ["all damage", "all damage, straightened"]
    plain = direct_prompt("Girls", "2001").removesuffix(ABSTAIN_ENDING)  # this first cell still asked without the don't-know ending
    assert all(r["prompt"] == plain + "Answer with the number only." for r in direct)
    assert [r["image"] for r in rows if r["question"] == "abstain"] == ["all damage"]


def test_cell_never_prints_or_saves_the_token(run):
    saved = "".join(p.read_text(encoding="utf-8") for p in run.folder.glob("*.jsonl"))
    assert SECRET not in run.printed and SECRET not in saved


def test_cell_prints_the_table_and_gpu_facts(run):
    for text in ("FAKE GPU", "Load time", "Peak GPU memory", "[47, 58, 71, 77]", "unclear", "roughly 58%"):
        assert text in run.printed


@pytest.mark.parametrize("name, number", [("clean", 15), ("tilt", 16), ("blur", 17), ("all damage", 18)])
def test_cell_draws_the_same_pictures_as_the_repo(run, name, number):
    ours = np.asarray(draw_graph(SPECS[number - 1])).astype(int)
    assert np.abs(ours - np.asarray(run.images[name]).astype(int)).max() <= 2


@pytest.mark.parametrize("name", ["tilt, straightened", "all damage, straightened"])
def test_cell_really_straightens(run, name):
    assert estimate_tilt(run.images[name]) == pytest.approx(0, abs=0.1)
