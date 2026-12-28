"""Count the results. Used by evaluate.py and by the Kaggle run. A missing result says NOT MEASURED YET."""
from __future__ import annotations

from dataclasses import astuple, dataclass
from pathlib import Path
from statistics import mean, median

from chhoo.ocr import plain
from chhoo.parsing import ReadingError, WholeReading, parse_whole
from chhoo.pipeline import load_readings
from chhoo.readers import GRAPH_KINDS
from chhoo.schema import Value
from chhoo.summary import TOLERANCE_FRACTION
from chhoo.synthetic import SPECS, Spec, truth_of

MISSING = "NOT MEASURED YET"
GPU_PRICE = 0.70  # US dollars for one hour of two NVIDIA T4: 2 x $0.35, Google Cloud list price seen on 27 Dec 2026
MIN_OVERLAP = 0.5  # of two boxes, to call them the same graph
ROUNDING = 1e-9

Key = tuple[str, str]


@dataclass(frozen=True)
class Tally:
    """Counts of values. hidden: Patram was correct, but the checks hid the number."""
    values: int = 0
    correct: int = 0
    wrong: int = 0
    hidden: int = 0

    def __add__(self, other: Tally) -> Tally:
        return Tally(*(a + b for a, b in zip(astuple(self), astuple(other))))


def right_answer(answer: float, true: float, allowed: float) -> bool:
    return abs(answer - true) <= allowed + ROUNDING


def tally(truth: dict[Key, float], patram: dict[Key, float | None], checked: tuple[Value, ...], allowed: float) -> tuple[Tally, Tally]:
    """(Patram alone, Patram with our checks). Alone: every number it gives is shown."""
    shown = {(v.series, v.category): v.value for v in checked if v.is_confirmed}
    good = {key for key, true in truth.items() if patram.get(key) is not None and right_answer(patram[key], true, allowed)}
    answered = sum(patram.get(key) is not None for key in truth)
    kept = sum(key in shown for key in truth)
    correct = sum(key in shown for key in good)
    return (Tally(len(truth), len(good), answered - len(good), 0),
            Tally(len(truth), correct, kept - correct, len(good) - correct))


def try_parse(raw: str) -> WholeReading | None:
    try:
        return parse_whole(raw)
    except ReadingError:
        return None


# ---------- true values typed by a person ----------

def label_truth(label: dict) -> tuple[dict[Key, float], float]:
    """(true values, allowed error). Without axis numbers the number must be exact, because it was printed."""
    keys = [(s, c) for s in label["series"] for c in label["categories"]]
    allowed = TOLERANCE_FRACTION * (label["axis"][1] - label["axis"][0]) if label["axis"] else 0.0
    return {key: value for key, value in zip(keys, label["values"]) if value is not None}, allowed


def _same_name(wanted: str, names: tuple[str, ...], place: int) -> tuple[str, bool]:
    """(name in the reading, is it the same name). Another name is looked up by its place: first or last."""
    for name in names:
        if plain(name) == plain(wanted):
            return name, True
    return names[place], not wanted and len(names) == 1


def score_label(label: dict, row: dict | None, checked: tuple[Value, ...]) -> tuple[Tally, Tally]:
    """Compare up to four true values with one reading. A right number under a wrong name is wrong."""
    truth, allowed = label_truth(label)
    whole = try_parse(row["whole_raw"]) if row else None
    if whole is None:
        return Tally(len(truth)), Tally(len(truth))
    answers = {(v.series, v.category): v for v in checked}
    alone = with_checks = Tally()
    for (series, category), true in truth.items():
        name, same_series = _same_name(series, whole.series, -1 if series == label["series"][1] != label["series"][0] else 0)
        word, same_category = _same_name(category, whole.categories, 0 if category == label["categories"][0] else -1)
        key, wanted = (name, word), true if same_series and same_category else float("inf")
        one = tally({key: wanted}, whole.values, (answers[key],) if key in answers else (), allowed)
        alone, with_checks = alone + one[0], with_checks + one[1]
    return alone, with_checks


def find_box(rows: list[dict], box: list[int]) -> dict | None:
    """The reading whose box covers the same place."""
    def overlap(row: dict) -> float:
        a = row["box"]
        shared = max(0, min(a[2], box[2]) - max(a[0], box[0])) * max(0, min(a[3], box[3]) - max(a[1], box[1]))
        both = (a[2] - a[0]) * (a[3] - a[1]) + (box[2] - box[0]) * (box[3] - box[1]) - shared
        return shared / both
    best = max(rows, key=overlap, default=None)
    return best if best is not None and overlap(best) >= MIN_OVERLAP else None


def compare_lines(alone: Tally, with_checks: Tally) -> list[str]:
    n = alone.values
    return [f"  {'':34}Patram alone   Patram + our checks",
            f"  {'Wrong numbers shown':34}{alone.wrong:>5} of {n:<6}{with_checks.wrong:>5} of {n}",
            f"  {'Correct numbers shown':34}{alone.correct:>5} of {n:<6}{with_checks.correct:>5} of {n}",
            f"  {'Correct numbers hidden by mistake':34}{alone.hidden:>5} of {n:<6}{with_checks.hidden:>5} of {n}"]


# ---------- the Kaggle run ----------

def synthetic_number(row: dict) -> int:
    return int(row["graph_id"].split("-p")[1][:3])


def truth_for(spec: Spec, whole: WholeReading | None) -> dict[Key, float]:
    """A graph with one series has no legend, so its name is not on the picture and any name is right."""
    truth = truth_of(spec)
    if whole and len(whole.series) == 1 and len(spec.values) == 1:
        return {(whole.series[0], category): value for (_, category), value in truth.items()}
    return truth


def alone_on_synthetic(row: dict, number: int) -> Tally:
    spec, whole = SPECS[number - 1], try_parse(row["raw"])
    allowed = TOLERANCE_FRACTION * (spec.ticks[-1] - spec.ticks[0])
    return tally(truth_for(spec, whole), whole.values if whole else {}, (), allowed)[0]


def damage_lines(rows: list[dict]) -> list[str]:
    from chhoo.gpu_run import COVERED, DAMAGE
    lines = ["Damage tests: Patram alone on one graph with 8 values, clean and damaged"]
    if not rows:
        return [*lines, f"  {MISSING}"]
    for row in rows:
        if row["question"] != "json":
            lines += [f"  {row['image']}, {row['question']} question about the covered bar ({', '.join(COVERED)}): {row['raw'][:120]!r}"]
            continue
        found = alone_on_synthetic(row, DAMAGE[row["image"].removesuffix(", straightened")])
        lines += [f"  {row['image']}: {found.correct} of {found.values} correct, {found.wrong} wrong, {row['seconds']:.0f} s"]
    return lines


def benchmark_lines(rows: list[dict]) -> list[str]:
    lines = ["Public benchmark: ChartQA, bar and line charts only (GPL-3.0, read at run time, not copied)"]
    if not rows:
        return [*lines, f"  {MISSING}"]
    lines += [f"  Patram alone: {sum(r['right'] for r in rows)} of {len(rows)} right (numbers may be 5% off, the usual ChartQA rule)"]
    for name, values in (("part", ("human", "augmented")), ("kind", ("bar", "line"))):
        some = [(v, [r["right"] for r in rows if r[name] == v]) for v in values]
        lines += ["  " + ", ".join(f"{v}: {sum(right)} of {len(right)}" for v, right in some if right)]
    return [*lines, f"  Middle response time: {median(r['seconds'] for r in rows):.1f} s",
            "  Patram may have seen ChartQA in training, so this can be too good. Our checks are not part of this test."]


def precision_lines(full: list[dict], four: list[dict], loads: list[dict]) -> list[str]:
    lines = ["4-bit or full weights, Patram alone on the same synthetic graphs"]
    errors = [row["error"] for row in loads if row["precision"] == "4-bit" and "error" in row]
    same = {row["graph_id"] for row in full} & {row["graph_id"] for row in four}
    if not same:
        return [*lines, f"  {MISSING}" + (f" (4-bit did not run: {errors[-1]})" if errors else "")]
    lines += [f"  {len(same)} graphs"]
    for name, rows in (("full", full), ("4-bit", four)):
        rows = [row for row in rows if row["graph_id"] in same]
        found = sum((alone_on_synthetic(row, synthetic_number(row)) for row in rows), Tally())
        peaks = [sum(row["peak_gib"]) for row in loads if row["precision"] == name and "peak_gib" in row]
        memory = f"{max(peaks):.1f} GiB" if peaks else MISSING
        lines += [f"  {name}: {found.correct} of {found.values} values correct, {found.wrong} wrong, "
                  f"{mean(row['seconds'] for row in rows):.1f} s for each graph, highest GPU memory {memory}"]
    return lines


def cost_per_1000_pages(pages_per_minute: float) -> float:
    return 1000 / pages_per_minute / 60 * GPU_PRICE


def speed_lines(areas: list[dict], readings: list[dict]) -> list[str]:
    """Only the test pages. Loading the model is not counted."""
    lines = ["Speed and cost on the test pages (loading the model is not counted)"]
    areas, readings = ([row for row in rows if row.get("group") == "test"] for rows in (areas, readings))
    if not areas or not readings:
        return [*lines, f"  {MISSING}"]
    total = sum(r["heron_seconds"] + sum(a["seconds"] for a in r["areas"]) for r in areas) + sum(r["seconds"] for r in readings)
    speed = 60 * len(areas) / total
    direct = [answer["seconds"] for row in readings for answer in row["direct"]]
    return [*lines, f"  {len(areas)} pages in {total:.0f} seconds: {speed:.2f} pages for each minute",
            f"  Middle response time: {median(r['whole_seconds'] for r in readings):.1f} s for a whole graph"
            + (f", {median(direct):.1f} s for one direct question" if direct else ""),
            "  Cost for 1,000 pages = 1000 / pages per minute / 60 x price of one hour",
            f"    1000 / {speed:.2f} / 60 x ${GPU_PRICE:.2f} = ${cost_per_1000_pages(speed):.2f}",
            "  Price: two NVIDIA T4 at $0.35 each for one hour, Google Cloud list price on 27 Dec 2026, computer not included."
            " Kaggle itself was free."]


def kaggle_summary(folder: Path) -> str:
    """The short text at the end of the Kaggle run. Real graphs are counted later, with the true values typed by a person."""
    rows = {name: load_readings(folder / f"{name}.jsonl") for name in (
        "damage", "readings.areas", "readings", "synthetic_full", "synthetic_4bit", "benchmark", "loads")}
    kinds = [area["kind"] for row in rows["readings.areas"] for area in row["areas"]]
    lines = [f"Pages searched: {len(rows['readings.areas'])}. Pictures found: {len(kinds)}, "
             f"bar or line graphs: {sum(kind in GRAPH_KINDS for kind in kinds)}. Graphs read: {len(rows['readings'])}."]
    for part in (damage_lines(rows["damage"]), benchmark_lines(rows["benchmark"]),
                 precision_lines(rows["synthetic_full"], rows["synthetic_4bit"], rows["loads"]),
                 speed_lines(rows["readings.areas"], rows["readings"])):
        lines += ["", *part]
    return "\n".join(lines)
