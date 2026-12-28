"""The real reader: Patram 1.5 on our own GPU. Heavy imports happen only in load_patram."""
from __future__ import annotations

import time
from collections.abc import Callable

from PIL import Image

from chhoo.finder import KIND_PROMPT, KIND_TOKENS, FindPictures, parse_kind
from chhoo.readers import Box, Reader

MODEL_ID = "bharatgenai/Patram1.5-7B"
REVISION = "02bef1fe7f87ee19288aacca852a7314567e3d96"  # fixed, so results can be repeated
JSON_TOKENS, DIRECT_TOKENS = 1024, 64  # real graphs can have 30 values; a cut-off answer cannot be used

JSON_PROMPT = """Read this bar or line graph. Return only JSON, no other text, in this form:
{"graph_type": "bar or line", "title": "...", "x_axis": {"label": "...", "unit": "..."},
"y_axis": {"label": "...", "unit": "...", "ticks": [every number printed on the value axis]},
"series": ["name", ...], "categories": ["name", ...], "values": {"series name": [number, ...]}}
Give one value per category, in the same order. A value can lie between two axis numbers.
If a value is covered or cannot be read clearly, write "unclear" in place of the number."""

# The model card gives no abstain prompt. It says the model answers "I don't know" when text
# cannot be read as asked, so we use those words.
ABSTAIN_ENDING = """If this cannot be read from the page as asked, say "I don't know"."""

AskModel = Callable[[Image.Image, str, int], str]


def plain_prompt(series: str, category: str) -> str:
    """Only for the damage test. Without the ending below, Patram invented numbers for a hidden bar."""
    return f"In this graph, what is the value of {series} for {category}? Answer with the number only."


def direct_prompt(series: str, category: str) -> str:
    return f"In this graph, what is the value of {series} for {category}? {ABSTAIN_ENDING}"


class PatramReader(Reader):
    """Reads graphs with Patram. Hand-marked boxes, if given for a page, replace the automatic search."""

    name = "patram-1.5-7b"
    is_mock = False

    def __init__(self, ask: AskModel, find_pictures: FindPictures, run_details: dict,
                 marked_by_hand: dict[str, list[Box]] | None = None) -> None:
        self._ask, self._find_pictures, self._run_details = ask, find_pictures, run_details
        self._marked_by_hand = marked_by_hand or {}

    def marked_areas(self, page_id: str) -> list[dict] | None:
        boxes = self._marked_by_hand.get(page_id)
        return None if boxes is None else [{"box": list(box), "kind": "marked by hand"} for box in boxes]

    def find_areas(self, page: Image.Image, page_id: str) -> list[dict]:
        areas = []
        for picture in self._find_pictures(page):
            start = time.perf_counter()
            raw = self._ask(page.crop(picture.box), KIND_PROMPT, KIND_TOKENS)
            areas.append({"box": list(picture.box), "score": picture.score, "kind": parse_kind(raw), "raw": raw,
                          "seconds": round(time.perf_counter() - start, 1)})
        return areas

    def read_whole(self, image: Image.Image, graph_id: str) -> str:
        return self._ask(image, JSON_PROMPT, JSON_TOKENS)

    def read_value(self, image: Image.Image, graph_id: str, series: str, category: str) -> str:
        return self._ask(image, direct_prompt(series, category), DIRECT_TOKENS)

    def details(self) -> dict:
        return self._run_details


def load_patram(token: str, four_bit: bool = False) -> tuple[AskModel, dict]:  # pragma: no cover - needs a GPU
    """Load the full model across all GPUs, or a 4-bit one on one GPU. Returns (ask function, facts about this run)."""
    import torch
    from transformers import AutoModelForImageTextToText
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    options = {"revision": REVISION, "token": token}
    processor_class = get_class_from_dynamic_module(
        "processing_patram15.Patram15Processor", MODEL_ID, **options)
    processor = processor_class.from_pretrained(MODEL_ID, trust_remote_code=True, **options)
    if four_bit:
        from transformers import BitsAndBytesConfig
        placing = {"device_map": {"": 0}, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["vision_tower", "adapter", "lm_head"])}  # the picture part fails in 4-bit, so only the language part is
    else:
        placing = {"device_map": "auto"}
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.bfloat16, **placing, **options).eval()

    def ask(image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                               return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return ask, {"gpu": " + ".join(gpus), "model_revision": REVISION}
