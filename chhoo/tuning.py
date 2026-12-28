"""Try the checks on the 8 graphs of the tuning pages, with pretend answers. This is not a test result and not Patram."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from PIL import Image

from chhoo.checking import check_graph
from chhoo.ocr import ReadText
from chhoo.parsing import WholeReading
from chhoo.schema import Axis
from chhoo.summary import TOLERANCE_FRACTION

TRUTH = Path("data/tuning_truth.json")
WRONG_STEPS = (0.021, 0.04, 0.1)  # parts of the axis range, up and down
CROPS = (0, 8, 15, 25, 40)  # pixels added on every side: the result changes with the crop, so several are tried
Key = tuple[str, str]


def load_truth(path: Path = TRUTH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["graphs"]


def true_values(graph: dict) -> dict[Key, float]:
    return {(s, c): v for s, row in graph["values"].items() for c, v in zip(graph["categories"], row) if v is not None}


def axis_range(graph: dict) -> float:
    """Without a value axis: from zero to the largest number."""
    return float(max(graph["ticks"]) - min(graph["ticks"])) if graph["ticks"] else float(max(true_values(graph).values()))


def _shown(graph: dict, image: Image.Image, answers: dict[Key, float], read_text: ReadText) -> dict[Key, tuple[str, float]]:
    keys = {(s, c): answers.get((s, c)) for s in graph["values"] for c in graph["categories"]}
    whole = WholeReading(graph["graph_type"], graph["figure"], Axis(), Axis("", "", tuple(graph["ticks"])),
                         tuple(graph["values"]), tuple(graph["categories"]), keys)
    return {(v.series, v.category): (v.status, v.value) for v in check_graph(image, whole, read_text) if v.is_confirmed}


def _try_crop(graph: dict, image: Image.Image, read_text: ReadText) -> dict[str, int]:
    """Correct answers for every value, then wrong ones: small and large steps, and the numbers of the next bar."""
    truth, size, cache = true_values(graph), axis_range(graph), {}

    def cached(picture: Image.Image) -> list:
        key = (picture.size, picture.tobytes())
        if key not in cache:
            cache[key] = read_text(picture)
        return cache[key]
    right = Counter(status for status, _ in _shown(graph, image, truth, cached).values())
    names = list(truth)
    moved = {key: truth[names[(i + 1) % len(names)]] for i, key in enumerate(names)}
    sheets = [{key: value + sign * step * size for key, value in truth.items()} for step in WRONG_STEPS for sign in (1, -1)]
    tried = shown = 0
    for sheet in [*sheets, moved]:
        wrong = {key: value for key, value in sheet.items() if abs(value - truth[key]) > TOLERANCE_FRACTION * size}
        got = _shown(graph, image, wrong, cached)
        tried, shown = tried + len(wrong), shown + sum(key in wrong for key in got)
    return {"values": len(truth), "measured": right["accepted"], "printed": right["printed"],
            "wrong_tried": tried, "wrong_shown": shown}


def try_graph(graph: dict, page: Image.Image, read_text: ReadText) -> list[dict[str, int]]:
    """One result for every crop."""
    left, top, right, bottom = graph["box"]
    return [_try_crop(graph, page.crop((left - m, top - m, right + m, bottom + m)), read_text) for m in CROPS]
