"""Early risk check: does the full Patram 1.5 load on Kaggle's two T4 GPUs?

Not part of the pipeline. Paste each CELL into its own Kaggle notebook cell.
Versions and the run_examples call come from the model card (read 26 Dec 2026).
The processor is loaded by class name: AutoProcessor returned only a tokenizer on Kaggle.
"""
# ---------------- CELL 1: install the versions named on the model card ----------------
# !pip install -q torch==2.10.0 torchvision transformers==4.57.6 accelerate einops pillow huggingface_hub

# ---------------- CELL 2: load the model and run its own sample questions ----------------
import sys
import time

import torch
from huggingface_hub import snapshot_download
from kaggle_secrets import UserSecretsClient
from transformers import AutoModelForImageTextToText
from transformers.dynamic_module_utils import get_class_from_dynamic_module

MODEL_ID = "bharatgenai/Patram1.5-7B"
GIB = 1024**3
token = UserSecretsClient().get_secret("HF_TOKEN")  # never print this

print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if torch.cuda.device_count() < 2:
    raise SystemExit("Need 2 GPUs. In Kaggle: Settings > Accelerator > GPU T4 x2.")

start = time.time()
folder = snapshot_download(MODEL_ID, token=token)
print(f"Download: {time.time() - start:.0f} s | model version: {folder.rsplit('/', 1)[-1]}")

start = time.time()
try:
    processor_class = get_class_from_dynamic_module(
        "processing_patram15.Patram15Processor", MODEL_ID, token=token)
    processor = processor_class.from_pretrained(MODEL_ID, trust_remote_code=True, token=token)
    model = AutoModelForImageTextToText.from_pretrained(
        folder, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="auto",  # the model card uses one GPU; one T4 is too small, so we split
        max_memory={0: "12GiB", 1: "13GiB"},
    ).eval()
except torch.cuda.OutOfMemoryError:
    raise SystemExit("OUT OF MEMORY while loading. Restart the session, then send me this message.")
print(f"Load: {time.time() - start:.0f} s")

places = {str(place) for place in getattr(model, "hf_device_map", {}).values()}
print("Model parts are on:", places)
if places & {"cpu", "disk"}:
    print("WARNING: part of the model is not on a GPU. It will be very slow.")

sys.path.insert(0, folder)
from examples.hf_examples import run_examples  # noqa: E402  (file ships with the model)

start = time.time()
try:
    run_examples(model, processor, MODEL_ID, token)
    print(f"All sample questions: {time.time() - start:.0f} s")
except torch.cuda.OutOfMemoryError:
    print("OUT OF MEMORY while answering. Loading worked, answering did not.")
for i in range(torch.cuda.device_count()):
    print(f"GPU {i} peak memory: {torch.cuda.max_memory_allocated(i) / GIB:.1f} GiB")
