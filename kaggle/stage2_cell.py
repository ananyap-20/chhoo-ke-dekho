# Hear The Graph, Stage 2: a small Patram 1.5 test on ONE invented graph, damaged in different ways.
# Fresh Kaggle session, GPU T4 x2, internet on, secret HF_TOKEN. Paste all of this into one cell.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "accelerate", "einops"], check=True)
import io
import json
import math
import time
from pathlib import Path
import cv2
import matplotlib
import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from kaggle_secrets import UserSecretsClient
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from PIL import Image
from transformers import AutoModelForImageTextToText
from transformers.dynamic_module_utils import get_class_from_dynamic_module
MID, REVISION = "bharatgenai/Patram1.5-7B", "02bef1fe7f87ee19288aacca852a7314567e3d96"
WORK = Path("/kaggle/working/stage2")  # own folder, so old files cannot get mixed in
WORK.mkdir(parents=True, exist_ok=True)
OUT = WORK / "readings.jsonl"
YEARS = ["1981", "1991", "2001", "2011"]
TRUE = {"Boys": [47, 58, 71, 77], "Girls": [23, 31, 46, 62]}
JSON_PROMPT = """Read this bar or line graph. Return only JSON, no other text, in this form:
{"graph_type": "bar or line", "title": "...", "x_axis": {"label": "...", "unit": "..."},
"y_axis": {"label": "...", "unit": "...", "ticks": [every number printed on the value axis]},
"series": ["name", ...], "categories": ["name", ...], "values": {"series name": [number, ...]}}
Give one value per category, in the same order. A value can lie between two axis numbers.
If a value is covered or cannot be read clearly, write "unclear" in place of the number."""
DIRECT = "In this graph, what is the value of Girls for 2001? Answer with the number only."
ABSTAIN = "In this graph, what is the value of Girls for 2001? " + """If this cannot be read from the page as asked, say "I don't know"."""
if torch.cuda.device_count() < 2:
    raise SystemExit("Turn on 2 GPUs first: Settings > Accelerator > GPU T4 x2.")

# ---------- Draw the graph and its damaged versions ----------
@matplotlib.rc_context(matplotlib.rcParamsDefault)  # same look on every machine
def draw(ink):
    figure = Figure(figsize=(6.4, 4.4), dpi=150, layout="constrained")
    ax = figure.subplots()
    for name, shift, colour in (("Boys", -0.175, "#4477aa"), ("Girls", 0.175, "#ddaa33")):
        ax.bar(np.arange(4) + shift, TRUE[name], 0.35, label=name, color=colour, edgecolor="black")
    ax.set(title="Literacy Rate in a State", xlabel="Census year", ylabel="Literacy rate (%)", ylim=(0, 90))
    ax.set(yticks=range(0, 91, 10), axisbelow=True)
    ax.set_xticks(range(4), YEARS)
    ax.grid(axis="y", alpha=0.4)
    ax.legend(loc="upper left")
    if ink:  # hides the top of Girls 2001
        ax.add_patch(Ellipse((2.175, 44), 0.4375, 28, color="black", zorder=10))
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150)
    return Image.open(buffer).convert("RGB")
def rotate(image, degrees):
    w, h = image.size
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = math.ceil(w * cos + h * sin), math.ceil(w * sin + h * cos)
    m[:, 2] += ((new_w - w) / 2, (new_h - h) / 2)
    return Image.fromarray(cv2.warpAffine(np.asarray(image), m, (new_w, new_h), flags=cv2.INTER_CUBIC,
                                          borderValue=(255, 255, 255)))
def blur(image):
    return Image.fromarray(cv2.GaussianBlur(np.asarray(image), (0, 0), 2.0))
def straighten(image):  # finds the angle from the picture itself; it is not told the true angle
    ys, xs = np.nonzero(cv2.Canny(np.asarray(image.convert("L")), 30, 90))
    def sharpness(degrees):
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        lines = [np.rint(v).astype(int) for v in (ys * c + xs * s, xs * c - ys * s)]
        return sum(int((np.bincount(v - v.min()) ** 2).sum()) for v in lines)
    rough = max(np.arange(-8, 8.1, 0.25), key=sharpness)
    tilt = max(np.arange(rough - 0.5, rough + 0.51, 0.05), key=sharpness)
    print(f"Straightening: measured tilt {tilt:.2f} degrees")
    return rotate(image, -tilt)
IMAGES = {"clean": draw(False), "blur": blur(draw(False)), "tilt": rotate(draw(False), 2),
          "all damage": blur(rotate(draw(True), 2))}
IMAGES |= {f"{name}, straightened": straighten(IMAGES[name]) for name in ("tilt", "all damage")}
for name, image in IMAGES.items():
    image.save(WORK / f"{name.replace(', ', '_').replace(' ', '_')}.png")

# ---------- Load Patram once ----------
GPU = " + ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
if "model" not in globals():
    token, start = UserSecretsClient().get_secret("HF_TOKEN"), time.time()
    snapshot_download(MID, revision=REVISION, token=token)
    download_seconds, start = time.time() - start, time.time()
    Proc = get_class_from_dynamic_module("processing_patram15.Patram15Processor", MID, revision=REVISION, token=token)
    processor = Proc.from_pretrained(MID, revision=REVISION, trust_remote_code=True, token=token)
    model = AutoModelForImageTextToText.from_pretrained(
        MID, revision=REVISION, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto", token=token).eval()
    load_seconds = time.time() - start
    del token
    if {"cpu", "disk"} & {str(place) for place in getattr(model, "hf_device_map", {}).values()}:
        print("WARNING: part of the model is not on a GPU, so times will be slow and not comparable.")

# ---------- Ask, and save every answer at once ----------
rows = [json.loads(line) for line in OUT.read_text().splitlines()] if OUT.exists() else []
def ask(name, question, prompt, limit):
    if any((r["image"], r["question"]) == (name, question) for r in rows):
        return  # already answered: never ask twice
    content = [{"type": "image", "image": IMAGES[name]}, {"type": "text", "text": prompt}]
    start = time.time()
    inputs = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                           tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        new = model.generate(**inputs, max_new_tokens=limit, do_sample=False)[0][inputs["input_ids"].shape[1]:]
    row = {"image": name, "question": question, "raw": processor.decode(new, skip_special_tokens=True).strip(),
           "seconds": round(time.time() - start, 1), "cut_off": len(new) >= limit, "prompt": prompt, "gpu": GPU,
           "revision": REVISION, "transformers": transformers.__version__, "torch": torch.__version__}
    rows.append(row)
    with OUT.open("a") as file:
        file.write(json.dumps(row) + "\n")
    print(f"saved: {name} | {question} | {row['seconds']} s")
try:
    for name in IMAGES:
        ask(name, "json", JSON_PROMPT, 512)
    for name in ("all damage", "all damage, straightened"):
        ask(name, "direct", DIRECT, 64)
    ask("all damage", "abstain", ABSTAIN, 128)
except torch.cuda.OutOfMemoryError:
    print("OUT OF GPU MEMORY. Saved answers are safe. Do not run again yet: send this output first.")

# ---------- Results ----------
def number(answer):  # "47%" -> 47.0, "unclear" -> None
    try:
        return float(str(answer).strip().rstrip("%"))
    except ValueError:
        return None
print("\nImage | Series | True | Patram | Error (Patram - true) | Seconds")
for row in rows:
    if row["question"] != "json":
        continue
    try:
        answer = json.loads(row["raw"][row["raw"].index("{"):row["raw"].rindex("}") + 1])
        table = {s.lower(): dict(zip(map(str, answer["categories"]), v, strict=True)) for s, v in answer["values"].items()}
        for name, true in TRUE.items():
            found = [table[name.lower()][year] for year in YEARS]  # by name, not by position
            error = ["none" if number(p) is None else int(d) if (d := round(number(p) - t, 1)).is_integer() else d for p, t in zip(found, true)]
            print(row["image"], "|", name, "|", true, "|", found, "|", error, "|", row["seconds"])
    except (ValueError, KeyError, TypeError, AttributeError):
        print(row["image"], "| answer not usable, cut off:", row["cut_off"], "| raw:", row["raw"][:600])
print("\nGirls 2001 is hidden by ink in 'all damage'. True value: 46. Patram said:")
for row in rows:
    if row["question"] != "json":
        print(row["image"], "|", row["question"], "|", row["raw"], "|", row["seconds"], "s")
print(f"\nGPU: {GPU}\nDownload time: {download_seconds:.0f} s\nLoad time: {load_seconds:.0f} s")
print("Peak GPU memory:", [f"{torch.cuda.max_memory_allocated(i) / 1024**3:.1f} GiB" for i in range(torch.cuda.device_count())])
