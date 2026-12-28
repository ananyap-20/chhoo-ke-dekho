# Chhoo Ke Dekho: find bar and line graphs on 38 pages of two government reports.
# Docling Heron finds pictures. Patram 1.5 says bar, line or other. GPU T4 x2, internet on, secret HF_TOKEN.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "accelerate", "einops", "pypdfium2==5.16.0"], check=True)
import hashlib
import json
import re
import statistics
import time
import urllib.request
from pathlib import Path
import pypdfium2 as pdfium
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, RTDetrImageProcessor, RTDetrV2ForObjectDetection
from transformers.dynamic_module_utils import get_class_from_dynamic_module
MID, REVISION = "bharatgenai/Patram1.5-7B", "02bef1fe7f87ee19288aacca852a7314567e3d96"
HERON, HERON_REVISION = "docling-project/docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
SITE = "https://mospi.gov.in/sites/default/files/"
PDFS = {"wm2023": ("reports_and_publication/statistical_publication/Women_Men/mw23/CompetePublication_WM2023.pdf",
                   "fd8b54487c8e6da7984672c63179cbfe15102f9706311fb95989810ab8732e65"),
        "youth2022": ("publication_reports/Youth_in_India_2022.pdf",
                      "7fa46135c2169e42b1bd39b7ec811f06660ad75d4bf5b3a66721580c6f8900ef")}
PAGES = {"wm2023": [28, 29, 30, 38, 40, 42, 43, 66, 70, 72, 93, 95, 96, 98, 101, 102, 104, 133, 135, 137, 153, 155, 192],
         "youth2022": [42, 45, 49, 51, 54, 59, 61, 64, 65, 68, 78, 80, 81, 86, 89]}
KIND_PROMPT = "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other."
SETTINGS = MIN_SCORE, STRONG_SCORE, MIN_SIDE, MOSTLY_INSIDE, MARGIN, TOP_MARGIN = 0.3, 0.6, 0.05, 0.8, 0.02, 0.04
TEMP, OUT = Path("/kaggle/temp"), Path("/kaggle/working/graph_areas.jsonl")
TEMP.mkdir(parents=True, exist_ok=True)
rows = [json.loads(line) for line in OUT.read_text().splitlines()] if OUT.exists() else []
if any((row["settings"], row["prompt"]) != (list(SETTINGS), KIND_PROMPT) for row in rows):
    raise SystemExit("graph_areas.jsonl was made with other settings. Rename it, then run again.")
if torch.cuda.device_count() < 2:
    raise SystemExit("Turn on 2 GPUs first: Settings > Accelerator > GPU T4 x2.")

# ---------- Get the exact PDFs (kept out of the notebook output) ----------
def get_pdf(name):
    link, sha = PDFS[name]
    for path in [TEMP / f"{name}.pdf", *Path("/kaggle/input").rglob("*.pdf")]:
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            return path
    try:
        content = urllib.request.urlopen(SITE + link, timeout=180).read()
    except OSError as error:
        raise SystemExit(f"Kaggle could not download {name} ({error}). Add the PDF with Add Input > Upload, then run again.")
    if hashlib.sha256(content).hexdigest() != sha:
        raise SystemExit(f"{name}: the site sent a different file. Add the PDF with Add Input > Upload, then run again.")
    (TEMP / f"{name}.pdf").write_bytes(content)
    return TEMP / f"{name}.pdf"
IMAGES = {}
for name, numbers in PAGES.items():
    with pdfium.PdfDocument(get_pdf(name)) as pdf:
        IMAGES |= {f"{name}-p{n:03d}": pdf[n - 1].render(scale=150 / 72).to_pil().convert("RGB") for n in numbers}

# ---------- Heron finds pictures ----------
def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def inside(small, big):
    return area([*map(max, small[:2], big[:2]), *map(min, small[2:], big[2:])]) >= MOSTLY_INSIDE * area(small)
def without_repeats(boxes, scores):  # a box around two or more strong pictures is dropped, else the largest box wins
    if not boxes:
        return []
    big, rest = boxes[0], boxes[1:]
    inner = without_repeats([b for b in rest if inside(b, big) and scores[b] >= STRONG_SCORE], scores)
    return (inner if len(inner) > 1 else [big]) + without_repeats([b for b in rest if not inside(b, big)], scores)
def tidy(found, size):
    (w, h), scores = size, dict(found)
    kept = without_repeats(sorted((b for b in scores if b[2] - b[0] >= MIN_SIDE * w and b[3] - b[1] >= MIN_SIDE * h), key=area, reverse=True), scores)
    dx, up, down = round(MARGIN * w), round(TOP_MARGIN * h), round(MARGIN * h)
    return [((max(0, b[0] - dx), max(0, b[1] - up), min(w, b[2] + dx), min(h, b[3] + down)), scores[b])
            for b in sorted(kept, key=lambda b: (b[1], b[0]))]
heron_reader = RTDetrImageProcessor.from_pretrained(HERON, revision=HERON_REVISION)
heron = RTDetrV2ForObjectDetection.from_pretrained(HERON, revision=HERON_REVISION).to("cuda:0").eval()
def find_pictures(page):
    inputs = heron_reader(images=[page], return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        output = heron(**inputs)
    r = heron_reader.post_process_object_detection(output, target_sizes=torch.tensor([page.size[::-1]]), threshold=MIN_SCORE)[0]
    found = zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist())
    return tidy([(tuple(round(v) for v in b), round(s, 3)) for b, s, label in found
                 if heron.config.id2label[label].lower() == "picture"], page.size)
FOUND = {}
for page_id, page in IMAGES.items():
    start = time.time()
    FOUND[page_id] = (find_pictures(page), round(time.time() - start, 3))
del heron
torch.cuda.empty_cache()
print("Heron found", sum(len(f) for f, _ in FOUND.values()), "pictures on", len(FOUND), "pages")

# ---------- Patram says bar, line or other ----------
GPU = " + ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
if "model" not in globals() or "processor" not in globals():
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
    snapshot_download(MID, revision=REVISION, token=token)
    start = time.time()
    Proc = get_class_from_dynamic_module("processing_patram15.Patram15Processor", MID, revision=REVISION, token=token)
    processor = Proc.from_pretrained(MID, revision=REVISION, trust_remote_code=True, token=token)
    model = AutoModelForImageTextToText.from_pretrained(
        MID, revision=REVISION, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto", token=token).eval()
    del token
    print(f"Patram load time: {time.time() - start:.0f} s")
def ask_kind(image):
    content = [{"type": "image", "image": image}, {"type": "text", "text": KIND_PROMPT}]
    inputs = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                           tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        new = model.generate(**inputs, max_new_tokens=16, do_sample=False)[0][inputs["input_ids"].shape[1]:]
    return processor.decode(new, skip_special_tokens=True).strip()
def parse_kind(raw):
    words = re.findall(r"[a-z']+", raw.lower())
    kinds = {w.removesuffix("s") for w in words if w.removesuffix("s") in ("bar", "line", "other")}
    return kinds.pop() if len(kinds) == 1 and not {"not", "no"} & set(words) else "unclear"
for page_id, (pictures, heron_seconds) in FOUND.items():
    if any(row["page"] == page_id for row in rows):
        continue  # already done: never ask twice
    areas = []
    for box, score in pictures:
        start = time.time()
        raw = ask_kind(IMAGES[page_id].crop(box))
        areas.append({"box": box, "score": score, "kind": parse_kind(raw), "raw": raw, "seconds": round(time.time() - start, 1)})
    rows.append({"page": page_id, "size": IMAGES[page_id].size, "areas": areas, "heron_seconds": heron_seconds, "gpu": GPU,
                 "patram": REVISION, "heron": HERON_REVISION, "prompt": KIND_PROMPT, "settings": SETTINGS})
    with OUT.open("a") as file:
        file.write(json.dumps(rows[-1]) + "\n")
    print("saved:", page_id, [a["kind"] for a in areas])

# ---------- Times ----------
times = [a["seconds"] for row in rows for a in row["areas"]]
print(f"\nGPU: {GPU}\nHeron: middle time {statistics.median(r['heron_seconds'] for r in rows):.2f} s per page")
if times:
    print(f"Patram: {len(times)} questions, middle time {statistics.median(times):.1f} s, total {sum(times) / 60:.1f} minutes")
print("Peak GPU memory:", [f"{torch.cuda.max_memory_allocated(i) / 1024**3:.1f} GiB" for i in range(torch.cuda.device_count())])
print("Now download graph_areas.jsonl from the Output panel.")
