"""Everything that needs the GPU, in one run that can be stopped and started again.

kaggle/final_run_cell.py is made from this file. Every answer is saved at once, and saved work is never repeated.
"""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
import time
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chhoo import benchmark, finder
from chhoo.finder import HERON_REVISION, KIND_PROMPT, Picture
from chhoo.ocr import ReadText
from chhoo.patram_reader import DIRECT_TOKENS, JSON_PROMPT, JSON_TOKENS, REVISION, AskModel, PatramReader, direct_prompt, plain_prompt
from chhoo.pipeline import fingerprint, load_readings, read_graph, render_pages, save_all, to_line
from chhoo.readers import GRAPH_KINDS
from chhoo.straighten import straighten
from chhoo.synthetic import SPECS, draw_graph

HOURS = 8.0  # stop cleanly before Kaggle closes the session
FINDER_SETTINGS = (finder.MIN_SCORE, finder.STRONG_SCORE, finder.MIN_SIDE, finder.MOSTLY_INSIDE, finder.MARGIN, finder.TOP_MARGIN)
DAMAGE = {"clean": 15, "blur": 17, "tilt": 16, "all damage": 18}  # name -> number of the synthetic graph
COVERED = ("Girls", "2001")
FOUR_BIT_GRAPHS = 10
STRAIGHTEN = True  # Kaggle, 27 Dec 2026: a 2 degree tilt gave errors of 1 to 5, straightened 0 to 0.5 (one graph)
FILES = ("damage.jsonl", "pictures.jsonl", "readings.areas.jsonl", "readings.jsonl", "synthetic_full.jsonl",
         "synthetic_4bit.jsonl", "benchmark.jsonl", "loads.jsonl", "settings.jsonl", "graph_areas.jsonl")
Say = Callable[..., None]


class Stopped(Exception):
    """The time is over. Everything is saved."""


@dataclass(frozen=True)
class Models:
    """The heavy parts, so the run can be tested without a GPU."""
    load_patram: Callable[..., tuple[AskModel, dict]]
    load_heron: Callable[[str], Callable[[Image.Image], list[Picture]]]
    free_memory: Callable[[], None]
    peak_memory: Callable[[], list[float]]
    questions: Callable[[], list[benchmark.Question]]


class Store:
    """One results file. Rows are added at once, and a cut-off last line is dropped."""

    def __init__(self, path: Path) -> None:
        self._path, self.rows = path, load_readings(path)
        save_all(path, self.rows)

    def has(self, **wanted: object) -> bool:
        return any(all(row.get(name) == value for name, value in wanted.items()) for row in self.rows)

    def add(self, row: dict) -> None:
        with self._path.open("a", encoding="utf-8") as file:
            file.write(to_line(row))
        self.rows = [*self.rows, row]


class Clock:
    def __init__(self, hours: float) -> None:
        self._end = time.monotonic() + hours * 3600

    def check(self) -> None:
        if time.monotonic() >= self._end:
            raise Stopped("The time is over. Everything is saved. Run the cell again to go on.")


def _settings() -> str:
    parts = (REVISION, HERON_REVISION, KIND_PROMPT, JSON_PROMPT, JSON_TOKENS, FINDER_SETTINGS, benchmark.REVISION, benchmark.SEED)
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def page_list(plan: dict) -> list[tuple[str, int, str]]:
    """(document, page number, group). Test pages first."""
    parts = (("test_with_graphs", "test"), ("test_without_graphs", "test"), ("tuning", "tuning"))
    return [(doc, number, group) for part, group in parts for doc, numbers in plan[part].items() for number in numbers]


def _pages(todo: list[tuple[str, int, str]], pdfs: dict[str, Path]) -> Iterator[tuple[str, int, str, Image.Image]]:
    for doc, number, group in todo:
        yield doc, number, group, next(render_pages(pdfs[doc], {number}))[1]


def _page_id(doc: str, number: int) -> str:
    return f"{doc}-p{number:03d}"


def _use_older_areas(folder: Path, areas: Store, plan: dict) -> None:
    """The older cell find_graphs_cell.py saved the same facts in another file."""
    groups = {_page_id(doc, number): (doc, number, group) for doc, number, group in page_list(plan)}
    for row in load_readings(folder / "graph_areas.jsonl"):
        same = (row.get("patram"), row.get("heron"), row.get("prompt"), tuple(row.get("settings", ()))) == (
            REVISION, HERON_REVISION, KIND_PROMPT, FINDER_SETTINGS)
        if same and row["page"] in groups and not areas.has(page=row["page"]):
            areas.add(_area_row(plan, *groups[row["page"]], row["size"], row["areas"], row["heron_seconds"]))


def _area_row(plan: dict, doc: str, number: int, group: str, size: list[int], areas: list[dict], seconds: float) -> dict:
    document = plan["documents"][doc]
    return {"reader": PatramReader.name, "pdf_sha256": document["sha256"], "source_link": document["url"], "part_of_pdf": True,
            "page": _page_id(doc, number), "group": group, "size": list(size), "areas": areas, "heron_seconds": seconds}


def find_pictures(todo: list, pdfs: dict[str, Path], pictures: Store, areas: Store, models: Models, clock: Clock, say: Say) -> None:
    left = [item for item in todo if not (pictures.has(page=_page_id(*item[:2])) or areas.has(page=_page_id(*item[:2])))]
    if not left:
        return
    say(f"Heron looks for pictures on {len(left)} pages")
    find = models.load_heron("cuda:0")
    for doc, number, _, page in _pages(left, pdfs):
        clock.check()
        start = time.perf_counter()
        found = find(page)
        pictures.add({"page": _page_id(doc, number), "size": list(page.size), "heron_seconds": round(time.perf_counter() - start, 3),
                      "pictures": [[list(p.box), p.score] for p in found]})
    del find
    models.free_memory()


class Run:
    """The questions to Patram. The model is loaded only if a question is left."""

    def __init__(self, folder: Path, token: str, models: Models, clock: Clock, say: Say, read_text: ReadText) -> None:
        self._token, self._models, self._clock, self._say, self._read_text = token, models, clock, say, read_text
        self._ask, self._details, self._precision = None, {}, ""
        self.store = {name: Store(folder / name) for name in FILES if name not in ("settings.jsonl", "graph_areas.jsonl")}

    def _patram(self, precision: str = "full") -> AskModel:
        if self._precision != precision:
            self.unload()
            self._say(f"Loading Patram ({precision})")
            start = time.perf_counter()
            self._ask, self._details = self._load(precision)
            self._precision = precision
            self.store["loads.jsonl"].add({"precision": precision, "load_seconds": round(time.perf_counter() - start, 1), **self._details})
        return self._ask

    def _load(self, precision: str) -> tuple[AskModel, dict]:
        if precision == "4-bit":
            return self._models.load_patram(self._token, four_bit=True)
        try:
            return self._models.load_patram(self._token)
        except Exception as error:  # without the model nothing else can run
            raise SystemExit(f"Patram could not be loaded: {self.clean(error)}") from None

    def unload(self) -> None:
        if self._ask is not None:
            self.store["loads.jsonl"].add({"precision": self._precision, "peak_gib": self._models.peak_memory(), **self._details})
        self._ask, self._precision = None, ""
        self._models.free_memory()

    def _timed(self, image: Image.Image, prompt: str, limit: int, precision: str = "full") -> dict:
        self._clock.check()
        ask = self._patram(precision)
        start = time.perf_counter()
        raw = ask(image, prompt, limit)
        return {"raw": raw, "seconds": round(time.perf_counter() - start, 2)}

    def _safe(self, name: str, work: Callable[[], None]) -> None:
        """One question that breaks must not stop the others."""
        try:
            work()
        except Stopped:
            raise
        except Exception as error:
            self._say(f"{name} did not work and will be tried again in the next run: {self.clean(error)}")
            self._models.free_memory()

    def clean(self, error: Exception) -> str:
        return f"{type(error).__name__}: {error}".replace(self._token, "[hidden]")[:200]

    def damage(self) -> None:
        images = {name: draw_graph(SPECS[number - 1]) for name, number in DAMAGE.items()}
        images |= {f"{name}, straightened": straighten(images[name])[0] for name in ("tilt", "all damage")}
        direct = plain_prompt(*COVERED)
        questions = [(name, "json", JSON_PROMPT, JSON_TOKENS) for name in images]
        questions += [(name, "direct", direct, DIRECT_TOKENS) for name in ("all damage", "all damage, straightened")]
        questions += [(name, "abstain", direct_prompt(*COVERED), DIRECT_TOKENS) for name in ("clean", "all damage", "all damage, straightened")]
        store = self.store["damage.jsonl"]
        for name, question, prompt, limit in questions:
            if not store.has(image=name, question=question):
                self._safe(f"Damage test {name}", lambda: store.add(
                    {"image": name, "question": question, **self._timed(images[name], prompt, limit)}))

    def kinds(self, todo: list, pdfs: dict[str, Path], plan: dict) -> None:
        areas = self.store["readings.areas.jsonl"]
        found = {row["page"]: row for row in self.store["pictures.jsonl"].rows}
        left = [item for item in todo if not areas.has(page=_page_id(*item[:2]))]
        for doc, number, group, page in _pages(left, pdfs):
            saved = found[_page_id(doc, number)]
            pictures = [Picture(tuple(box), score) for box, score in saved["pictures"]]

            def ask_about_page() -> None:
                self._clock.check()
                reader = PatramReader(self._patram() if pictures else None, lambda _: pictures, {})
                kinds = reader.find_areas(page, saved["page"])
                areas.add(_area_row(plan, doc, number, group, saved["size"], kinds, saved["heron_seconds"]))
                self._say(f"{saved['page']}: {[a['kind'] for a in kinds]}")
            self._safe(saved["page"], ask_about_page)

    def graphs(self, todo: list, pdfs: dict[str, Path], plan: dict) -> None:
        store, areas = self.store["readings.jsonl"], {row["page"]: row for row in self.store["readings.areas.jsonl"].rows}
        for doc, number, group in todo:
            boxes = [tuple(a["box"]) for a in areas.get(_page_id(doc, number), {"areas": []})["areas"] if a["kind"] in GRAPH_KINDS]
            left = [(f"{_page_id(doc, number)}-g{i}", box) for i, box in enumerate(boxes, 1)]
            left = [(graph_id, box) for graph_id, box in left if not store.has(graph_id=graph_id)]
            if not left:
                continue
            page = next(render_pages(pdfs[doc], {number}))[1]
            document = plan["documents"][doc]
            for graph_id, box in left:
                def read() -> None:
                    self._clock.check()
                    reader = PatramReader(self._patram(), lambda _: [], self._details)
                    row = read_graph(reader, page, box, graph_id, STRAIGHTEN, self._read_text)
                    store.add({**row, "source_link": document["url"], "page": number, "pdf_sha256": document["sha256"], "group": group})
                    self._say(f"read: {graph_id}, {row['seconds']:.0f} s")
                self._safe(graph_id, read)

    def synthetic(self, precision: str, name: str, total: int) -> None:
        store = self.store[name]
        for number, spec in enumerate(SPECS[:total], start=1):
            graph_id = f"synthetic-p{number:03d}-g1"
            if not store.has(graph_id=graph_id):
                store.add({"graph_id": graph_id, "precision": precision,
                           **self._timed(draw_graph(spec), JSON_PROMPT, JSON_TOKENS, precision)})

    def benchmark(self) -> None:
        store = self.store["benchmark.jsonl"]
        if len(store.rows) >= benchmark.QUESTIONS or store.has(last=True):
            return
        questions = self._models.questions()
        for number, question in enumerate(questions, start=1):
            if not store.has(id=question.id):
                answer = self._timed(question.image, question.text + benchmark.ENDING, DIRECT_TOKENS)
                store.add({"id": question.id, "part": question.part, "kind": question.kind, "seconds": answer["seconds"],
                           "right": benchmark.is_right(answer["raw"], question.label), "last": number == len(questions)})

    def four_bit(self) -> None:
        try:
            self.synthetic("4-bit", "synthetic_4bit.jsonl", FOUR_BIT_GRAPHS)
        except Stopped:
            raise
        except Exception as error:
            self._ask, self._precision = None, ""
            self.store["loads.jsonl"].add({"precision": "4-bit", "error": self.clean(error)})
            self._say(f"The 4-bit test did not work: {self.clean(error)}")


def run(folder: Path, plan: dict, pdfs: dict[str, Path], token: str, models: Models, read_text: ReadText,
        say: Say = print, hours: float = HOURS) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    settings = Store(folder / "settings.jsonl")
    if settings.rows and not settings.has(settings=_settings()):
        raise SystemExit(f"{folder} was made with other settings. Rename it, then run again.")
    if not settings.rows:
        settings.add({"settings": _settings()})
    clock, todo = Clock(hours), page_list(plan)
    work = Run(folder, token, models, clock, say, read_text)
    _use_older_areas(folder, work.store["readings.areas.jsonl"], plan)
    find_pictures(todo, pdfs, work.store["pictures.jsonl"], work.store["readings.areas.jsonl"], models, clock, say)
    steps = (("1 of 6: bar, line or other", lambda: work.kinds(todo, pdfs, plan)),
             ("2 of 6: reading the graphs", lambda: work.graphs(todo, pdfs, plan)),
             ("3 of 6: public benchmark (ChartQA, GPL-3.0, not copied)", lambda: work._safe("The benchmark", work.benchmark)),
             ("4 of 6: damage tests", work.damage),
             ("5 of 6: synthetic graphs, full weights",
              lambda: work._safe("The synthetic test", lambda: work.synthetic("full", "synthetic_full.jsonl", len(SPECS)))),
             ("6 of 6: synthetic graphs, 4-bit", work.four_bit))
    for name, step in steps:
        say(f"\nStep {name}")
        step()
    work.unload()


def copy_older_results(inputs: Path, folder: Path) -> list[str]:
    """Results of an earlier session, added with Add Input. The newest longest file wins; nothing is overwritten."""
    copied = []
    for name in FILES:
        found = sorted(inputs.rglob(name), key=lambda path: path.stat().st_size)
        if found and not (folder / name).exists():
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy(found[-1], folder / name)
            copied.append(name)
    return copied


def get_pdf(name: str, document: dict, temporary: Path, inputs: Path) -> Path:
    """The exact PDF: already here, or uploaded by hand, or from the publisher."""
    path = temporary / f"{name}.pdf"
    for candidate in [path, *inputs.rglob("*.pdf")]:
        if candidate.exists() and fingerprint(candidate) == document["sha256"]:
            return candidate
    advice = "Add the PDF with Add Input > Upload, then run again."
    try:
        with urllib.request.urlopen(document["url"], timeout=300) as reply:
            content = reply.read()
    except OSError as error:
        raise SystemExit(f"Could not download {name} ({type(error).__name__}). {advice}") from None
    if hashlib.sha256(content).hexdigest() != document["sha256"]:
        raise SystemExit(f"{name}: the site sent a different file. {advice}")
    temporary.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def real_models() -> Models:  # pragma: no cover - needs a GPU
    import torch

    from chhoo.patram_reader import load_patram

    def free_memory() -> None:
        gc.collect()
        torch.cuda.empty_cache()

    def load(token: str, four_bit: bool = False) -> tuple[AskModel, dict]:
        torch.cuda.init()  # the counters below fail with "Invalid device argument" before this
        free_memory()
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
        return load_patram(token, four_bit)

    def peak_memory() -> list[float]:
        return [round(torch.cuda.max_memory_allocated(i) / 1024**3, 2) for i in range(torch.cuda.device_count())]

    return Models(load, finder.load_heron, free_memory, peak_memory, lambda: benchmark.choose(benchmark.open_archive()))
