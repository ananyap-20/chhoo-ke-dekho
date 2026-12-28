"""Find graphs on a page: Docling Heron finds pictures, Patram says bar, line or other.

Heron only gives areas. It never reads a graph.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

from chhoo.readers import Box

HERON_ID = "docling-project/docling-layout-heron"
HERON_REVISION = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
MIN_SCORE = 0.3  # Heron's own example uses 0.6. We go lower to miss less, because Patram sorts them after
MARGIN = 0.02  # part of the page added on each side, so axis numbers are not cut off
TOP_MARGIN = 0.04  # more at the top: on our tuning pages some titles sat just above the box
MIN_SIDE = 0.05  # smaller than this part of the page is a logo or a speck
MOSTLY_INSIDE = 0.8
STRONG_SCORE = 0.6  # only pictures this sure can split a larger box into separate graphs
KIND_TOKENS = 16
KIND_PROMPT = "Is this picture a bar graph, a line graph or something else? Answer with one word: bar, line or other."


@dataclass(frozen=True)
class Picture:
    box: Box
    score: float


FindPictures = Callable[[Image.Image], list[Picture]]


def parse_kind(raw: str) -> str:
    """'bar', 'line' or 'other' only when the answer is clear, else 'unclear'."""
    words = re.findall(r"[a-z']+", raw.lower())
    kinds = {word.removesuffix("s") for word in words if word.removesuffix("s") in ("bar", "line", "other")}
    return kinds.pop() if len(kinds) == 1 and not {"not", "no"} & set(words) else "unclear"


def add_margin(box: Box, size: tuple[int, int]) -> Box:
    (left, top, right, bottom), (width, height) = box, size
    dx, up, down = round(MARGIN * width), round(TOP_MARGIN * height), round(MARGIN * height)
    return max(0, left - dx), max(0, top - up), min(width, right + dx), min(height, bottom + down)


def _area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _inside(small: Box, big: Box) -> bool:
    shared = (max(small[0], big[0]), max(small[1], big[1]), min(small[2], big[2]), min(small[3], big[3]))
    return _area(shared) >= MOSTLY_INSIDE * _area(small)


def _without_repeats(boxes: list[Box], scores: dict[Box, float]) -> list[Box]:
    """Largest first. A box around two or more strong pictures is dropped, else the largest box wins."""
    if not boxes:
        return []
    big, rest = boxes[0], boxes[1:]
    inner = _without_repeats([box for box in rest if _inside(box, big) and scores[box] >= STRONG_SCORE], scores)
    outer = _without_repeats([box for box in rest if not _inside(box, big)], scores)
    return (inner if len(inner) > 1 else [big]) + outer


def tidy(pictures: list[Picture], size: tuple[int, int]) -> list[Picture]:
    """Drop specks and repeats, add a margin, and sort from top to bottom."""
    width, height = size
    scores = {p.box: p.score for p in pictures
              if p.box[2] - p.box[0] >= MIN_SIDE * width and p.box[3] - p.box[1] >= MIN_SIDE * height}
    kept = _without_repeats(sorted(scores, key=_area, reverse=True), scores)
    return [Picture(add_margin(box, size), scores[box]) for box in sorted(kept, key=lambda b: (b[1], b[0]))]


def load_heron(device: str = "cpu") -> FindPictures:  # pragma: no cover - needs the model weights
    """Load the layout model. Returns a function: page image -> tidy pictures."""
    import torch
    from transformers import RTDetrImageProcessor, RTDetrV2ForObjectDetection

    processor = RTDetrImageProcessor.from_pretrained(HERON_ID, revision=HERON_REVISION)
    model = RTDetrV2ForObjectDetection.from_pretrained(HERON_ID, revision=HERON_REVISION).to(device).eval()

    def find(page: Image.Image) -> list[Picture]:
        inputs = processor(images=[page], return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**inputs)
        found = processor.post_process_object_detection(
            output, target_sizes=torch.tensor([page.size[::-1]]), threshold=MIN_SCORE)[0]
        items = zip(found["boxes"].tolist(), found["scores"].tolist(), found["labels"].tolist())
        return tidy([Picture(tuple(round(v) for v in box), round(score, 3)) for box, score, label in items
                     if model.config.id2label[label].lower() == "picture"], page.size)

    return find
