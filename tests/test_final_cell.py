"""The one Kaggle cell, run in its own process with a fake GPU, fake models and a fake token. MOCK, for tests only."""
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

import build_final_cell

SECRET = "hf_FAKE_TOKEN_FOR_TEST"
FAKES = '''
import json, sys, types, subprocess, builtins, io, zipfile
from pathlib import Path
from PIL import Image
ROOT, GPUS = Path(sys.argv[1]), int(sys.argv[2])
cuda = types.SimpleNamespace(device_count=lambda: GPUS, empty_cache=lambda: None)
sys.modules["torch"] = types.SimpleNamespace(cuda=cuda)
sys.modules["kaggle_secrets"] = types.SimpleNamespace(UserSecretsClient=lambda: types.SimpleNamespace(get_secret=lambda name: "hf_FAKE_TOKEN_FOR_TEST"))
subprocess.run = lambda *a, **k: print("PIP", *a[0][3:])
text = Path("kaggle/final_run_cell.py").read_text(encoding="utf-8").replace("/kaggle/", f"{ROOT.as_posix()}/")
plan = json.loads((ROOT / "plan.json").read_text())
head, tail = text.split("from chhoo.ocr import load_ocr\\n", 1)
tail = tail.replace('json.loads(FILES["data/graph_test_pages.json"])', "PLAN")
space = {"__name__": "__main__", "PLAN": plan}
exec(compile(head, "cell", "exec"), space)
from chhoo import gpu_run
from chhoo.finder import Picture
from chhoo.gpu_run import Models
answer = json.dumps({"graph_type": "bar", "title": "T", "x_axis": {}, "y_axis": {"ticks": [0, 50]}, "series": ["A"], "categories": ["x"], "values": {"A": [10]}})
def load(token, four_bit=False):
    print("LOAD")
    return (lambda image, prompt, limit: "bar" if "one word: bar" in prompt else answer), {"gpu": "FAKE"}
gpu_run.real_models = lambda: Models(load, lambda device: lambda page: [Picture((0, 0, 90, 90), 0.9)], lambda: None, lambda: [1.0], lambda: [])
exec(compile("load_ocr = lambda: (lambda image: [])\\n" + tail, "cell", "exec"), space)
'''


@pytest.fixture
def kaggle(tmp_path):
    pdf = tmp_path / "input" / "mine" / "d.pdf"
    pdf.parent.mkdir(parents=True)
    Image.new("RGB", (200, 200), "white").save(pdf)
    document = {"title": "T", "url": "https://example.invalid/d.pdf", "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()}
    (tmp_path / "plan.json").write_text(json.dumps({"documents": {"d": document}, "test_with_graphs": {"d": [1]},
                                                    "test_without_graphs": {}, "tuning": {}}))
    (tmp_path / "working").mkdir()

    def start(gpus=2):
        return subprocess.run([sys.executable, "-c", FAKES, str(tmp_path), str(gpus)], capture_output=True, text=True, timeout=100)
    return tmp_path, start


def test_the_cell_is_up_to_date():
    assert build_final_cell.CELL.read_text(encoding="utf-8") == build_final_cell.build(), "Run: python build_final_cell.py"


def test_the_cell_carries_every_file_it_imports():
    names = build_final_cell.needed_modules()
    assert {"gpu_run", "results", "printed", "benchmark", "synthetic", "finder"} <= set(names)


def test_the_cell_runs_saves_and_continues(kaggle):
    folder, start = kaggle
    first = start()
    assert first.returncode == 0, first.stderr
    assert "Everything is done." in first.stdout and "NOT MEASURED YET" in first.stdout and "bitsandbytes" in first.stdout
    assert SECRET not in first.stdout + first.stderr
    with zipfile.ZipFile(folder / "working" / "chhoo_results.zip") as results:
        names = results.namelist()
        assert SECRET not in "".join(results.read(name).decode() for name in names)
    assert {"readings.jsonl", "readings.areas.jsonl", "damage.jsonl", "synthetic_full.jsonl"} <= set(names)
    second = start()
    assert second.returncode == 0 and "LOAD" not in second.stdout


def test_the_cell_asks_for_two_gpus_before_it_installs_anything(kaggle):
    result = kaggle[1](gpus=1)
    assert result.returncode != 0 and "Turn on 2 GPUs" in result.stderr and "PIP" not in result.stdout


def test_the_cell_never_prints_or_saves_the_token():
    text = Path("kaggle/final_run_template.py").read_text(encoding="utf-8")
    assert text.count("get_secret") == 1 and "gpu_run.run(OUT, plan, pdfs, UserSecretsClient().get_secret" in text
