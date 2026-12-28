"""PDF -> readings.jsonl (raw answers) -> graph records."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Collection, Iterator
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from chhoo.checking import DISAGREE, check_graph
from chhoo.ocr import ReadText
from chhoo.parsing import ReadingError, WholeReading, parse_whole
from chhoo.readers import GRAPH_KINDS, Box, Reader
from chhoo.schema import Axis, GraphRecord, Value
from chhoo.straighten import straighten

PAGE_DPI = 150
PDF_POINTS_PER_INCH = 72
NOT_CHECKED = "Not checked yet."
MAX_DIRECT = 4  # direct questions for one graph, because each one takes many seconds


def render_pages(pdf_path: Path, wanted: Collection[int] | None = None) -> Iterator[tuple[int, Image.Image]]:
    """Yield (page number starting at 1, page image). wanted: only these pages."""
    with pdfium.PdfDocument(pdf_path) as pdf:
        for index in range(len(pdf)):
            if wanted is not None and index + 1 not in wanted:
                continue
            image = pdf[index].render(scale=PAGE_DPI / PDF_POINTS_PER_INCH).to_pil()
            yield index + 1, image.convert("RGB")


def load_readings(path: Path) -> list[dict]:
    """Load saved readings. A cut-off last line (stopped run) is ignored."""
    if not path.exists():
        return []
    lines = path.read_bytes().removesuffix(b"\n").split(b"\n") if path.stat().st_size else []
    rows = []
    for number, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line.decode("utf-8")))
        except ValueError as error:
            if number == len(lines):
                break
            raise ValueError(f"{path} is damaged at line {number}") from error
    return rows


def to_line(row: dict) -> str:
    return json.dumps(row, ensure_ascii=True) + "\n"


def save_all(path: Path, rows: list[dict]) -> None:
    """Replace the file in one step, so a crash cannot lose saved readings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(to_line(row) for row in rows), encoding="utf-8")
    temporary.replace(path)


def fingerprint(pdf_path: Path) -> str:
    with open(pdf_path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _doubtful(whole: WholeReading, checked: tuple[Value, ...]) -> list[tuple[str, str]]:
    """Values worth a direct question: unclear, or the measurement does not agree.
    The answer is saved, but only the measurement can accept a number."""
    disagree = [(value.series, value.category) for value in checked if value.reason == DISAGREE]
    unclear = [key for key, number in whole.values.items() if number is None]
    return [*unclear, *disagree][:MAX_DIRECT if checked else None]


def _ask_direct(reader: Reader, crop: Image.Image, original: Image.Image, graph_id: str, whole_raw: str,
                read_text: ReadText | None) -> list[dict]:
    try:
        whole = parse_whole(whole_raw)
    except ReadingError:
        return []  # build_records reports the reason from the saved raw answer
    checked = check_graph(original, whole, read_text) if read_text else ()
    answers = []
    for series, category in _doubtful(whole, checked):
        start = time.perf_counter()
        raw = reader.read_value(crop, graph_id, series, category)
        answers.append({"series": series, "category": category, "raw": raw, "seconds": round(time.perf_counter() - start, 3)})
    return answers


def read_graph(reader: Reader, page: Image.Image, box: Box, graph_id: str, straighten_first: bool,
               read_text: ReadText | None = None) -> dict:
    """read_text: also measure now, and ask again about values the measurement does not support."""
    start = time.perf_counter()
    crop = straighten(page.crop(box))[0] if straighten_first else page.crop(box)
    whole_raw = reader.read_whole(crop, graph_id)
    whole_seconds = round(time.perf_counter() - start, 3)
    direct = _ask_direct(reader, crop, page.crop(box), graph_id, whole_raw, read_text)
    return {
        **reader.details(), "graph_id": graph_id, "box": list(box), "straightened": straighten_first,
        "reader": reader.name, "is_mock": reader.is_mock,
        "whole_raw": whole_raw, "direct": direct, "whole_seconds": whole_seconds,
        "seconds": round(time.perf_counter() - start, 3),
    }


def areas_path(readings_path: Path) -> Path:
    """Every area found on every page, with the ones Patram rejected."""
    return readings_path.with_name(readings_path.stem + ".areas.jsonl")


def _page_areas(reader: Reader, page: Image.Image, page_id: str, path: Path, saved: dict[str, list[dict]],
                run: dict) -> list[dict]:
    """Areas of one page: marked by hand, or saved before, or searched now and saved at once."""
    marked = reader.marked_areas(page_id)
    if marked is not None:
        return marked
    if page_id not in saved:
        areas = reader.find_areas(page, page_id)
        with path.open("a", encoding="utf-8") as file:
            file.write(to_line({**run, "page": page_id, "areas": areas}))
        return areas
    return saved[page_id]


def read_pdf(pdf_path: Path, source_link: str, reader: Reader, out_path: Path,
             straighten_first: bool = False, on_page: Callable[[int], None] = lambda _: None) -> list[dict]:
    """Read every graph, saving after each one. Graphs already saved are skipped.

    straighten_first: turn the image straight before Patram sees it. The Kaggle test decides if this helps.
    """
    rows = load_readings(out_path)
    if any(row["straightened"] != straighten_first for row in rows):
        raise ValueError(f"{out_path} was made with the other straightening setting. Use a new file.")
    pdf_hash = fingerprint(pdf_path)
    run = {"reader": reader.name, "pdf_sha256": pdf_hash, "source_link": source_link}
    area_rows = load_readings(areas_path(out_path))
    if any({name: row[name] for name in run} != run for row in [*rows, *area_rows]):
        raise ValueError(f"{out_path} was made by a different reader or PDF, or has another source link. "
                         "Use a new file.")
    save_all(out_path, rows)  # drops a cut-off last line before we add more
    save_all(areas_path(out_path), area_rows)
    saved_areas = {row["page"]: row["areas"] for row in area_rows}
    done = {row["graph_id"]: row["box"] for row in rows}
    with out_path.open("a", encoding="utf-8") as file:
        for page_number, page in render_pages(pdf_path):
            on_page(page_number)
            page_id = f"{Path(pdf_path).stem}-p{page_number:03d}"
            areas = _page_areas(reader, page, page_id, areas_path(out_path), saved_areas, run)
            boxes = [tuple(area["box"]) for area in areas if area["kind"] in GRAPH_KINDS]
            for index, box in enumerate(boxes, start=1):
                graph_id = f"{page_id}-g{index}"
                if graph_id in done:
                    if done[graph_id] != list(box):
                        raise ValueError(f"{graph_id} was already read with another box. Use a new file.")
                    continue
                row = {**read_graph(reader, page, box, graph_id, straighten_first),
                       "source_link": source_link, "page": page_number,
                       "pdf_sha256": pdf_hash}
                file.write(to_line(row))
                file.flush()
                rows = [*rows, row]
    return rows


def _to_value(whole: WholeReading, series: str, category: str) -> Value:
    number = whole.values[(series, category)]
    if number is None:
        return Value(series, category, None, "not_reliable", "The reader could not read this value clearly.")
    return Value(series, category, number, "not_checked", NOT_CHECKED)


def check_rows(pdf_path: Path, rows: list[dict], read_text: ReadText) -> dict[str, tuple[Value, ...]]:
    """Measure every graph on the original page and compare with Patram: graph id -> checked values."""
    if {row["pdf_sha256"] for row in rows} - {fingerprint(pdf_path)}:
        raise ValueError(f"{pdf_path} is not the PDF these readings came from.")
    checks = {}
    for number, page in render_pages(pdf_path, {row["page"] for row in rows}):
        for row in (row for row in rows if row["page"] == number):
            try:
                whole = parse_whole(row["whole_raw"])
            except ReadingError:
                continue  # build_records reports the reason
            checks[row["graph_id"]] = check_graph(page.crop(row["box"]), whole, read_text)
    return checks


def _build_record(row: dict, checked: tuple[Value, ...] | None) -> GraphRecord:
    shared = {"id": row["graph_id"], "source_link": row["source_link"],
              "page": row["page"], "is_mock": row["is_mock"]}
    try:
        whole = parse_whole(row["whole_raw"])
    except ReadingError as error:
        return GraphRecord(**shared, graph_type=None, title="", x_axis=Axis(), y_axis=Axis(), series=(),
                           categories=(), values=(), status="failed", reason=str(error))
    values = checked or tuple(_to_value(whole, s, c) for s in whole.series for c in whole.categories)
    return GraphRecord(**shared, graph_type=whole.graph_type, title=whole.title, x_axis=whole.x_axis,
                       y_axis=whole.y_axis, series=whole.series, categories=whole.categories,
                       values=values, status="checked" if checked else "not_checked",
                       reason="" if checked else NOT_CHECKED)


def build_records(rows: list[dict], checks: dict[str, tuple[Value, ...]] | None = None) -> list[GraphRecord]:
    """Without checks every number stays "not_checked" and is never shown."""
    return [_build_record(row, (checks or {}).get(row["graph_id"])) for row in rows]
