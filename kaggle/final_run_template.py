# Hear The Graph: everything that is left on the GPU, in one cell. Made by build_final_cell.py, do not edit.
# Before you run it: Settings > Accelerator > GPU T4 x2, Internet on, Add-ons > Secrets > HF_TOKEN on.
# If it stops, run it again: saved work is skipped. In a new session, first add chhoo_results.zip with Add Input > Upload.
import subprocess, sys
import torch
if torch.cuda.device_count() < 2:
    raise SystemExit("Turn on 2 GPUs first: Settings > Accelerator > GPU T4 x2.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "accelerate", "einops", "bitsandbytes",
                "pypdfium2==5.16.0", "rapidocr==3.10.1", "onnxruntime==1.32.0"], check=True)
import gc
import json
import shutil
from pathlib import Path

# ---------- The project's own files ----------
FILES = {"chhoo/__init__.py": ""}
# __FILES__

# ---------- Run ----------
PROJECT, OUT, INPUTS = Path("/kaggle/temp/chhoo_project"), Path("/kaggle/working/chhoo_results"), Path("/kaggle/input")
for name, text in FILES.items():
    (PROJECT / name).parent.mkdir(parents=True, exist_ok=True)
    (PROJECT / name).write_text(text, encoding="utf-8")
for name in [name for name in sys.modules if name.split(".")[0] == "chhoo"]:
    del sys.modules[name]  # a second run must use the files above
sys.path.insert(0, str(PROJECT))
for name in ("model", "heron", "processor"):
    globals().pop(name, None)  # an older cell may still hold the GPU memory
gc.collect()
torch.cuda.empty_cache()

from kaggle_secrets import UserSecretsClient
from chhoo import gpu_run, results
from chhoo.ocr import load_ocr

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "graph_areas.jsonl").write_text(FILES["data/observed/graph_areas_2026-12-27.jsonl"], encoding="utf-8")
plan = json.loads(FILES["data/graph_test_pages.json"])
older = gpu_run.copy_older_results(INPUTS, OUT) + gpu_run.copy_older_results(OUT.parent, OUT)
print("Used again from an earlier run:", ", ".join(older) or "nothing")
pdfs = {name: gpu_run.get_pdf(name, document, Path("/kaggle/temp"), INPUTS) for name, document in plan["documents"].items()}
try:
    gpu_run.run(OUT, plan, pdfs, UserSecretsClient().get_secret("HF_TOKEN"), gpu_run.real_models(), load_ocr())
    print("\nEverything is done.")
except gpu_run.Stopped as stopped:
    print(f"\n{stopped}")
finally:
    shutil.make_archive("/kaggle/working/chhoo_results", "zip", OUT)
    print("\n" + results.kaggle_summary(OUT))
    print("\nNow download chhoo_results.zip from the Output panel.")
