"""Print every result: python evaluate.py

Put the files from chhoo_results.zip and graph_labels.json in the folder results/. Missing results say NOT MEASURED YET.
python evaluate.py --recheck   also tests the checks again on synthetic and tuning graphs (some minutes, no Patram).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from check_synthetic import count_printed, count_random
from chhoo.checking import check_graph
from chhoo.finder_score import report
from chhoo.ocr import ReadText, load_ocr
from chhoo.pipeline import check_rows, load_readings, render_pages
from chhoo.results import (MISSING, Tally, benchmark_lines, compare_lines, damage_lines, find_box, precision_lines, score_label, speed_lines,
                           synthetic_number, tally, truth_for, try_parse)
from chhoo.readers import GRAPH_KINDS
from chhoo.schema import Value
from chhoo.summary import TOLERANCE_FRACTION
from chhoo.synthetic import SPECS, draw_graph
from chhoo.tuning import load_truth, true_values, try_graph
from graph_test import PAGES, get_pdf

MEASURED = Path("data/measured/checks.json")
PRINTED_TRUTH = Path("data/printed_truth.json")
GRAPHS_EACH = 10
MEASURED_SEEDS, PRINTED_SEEDS = range(6001, 6017), range(5001, 5013)  # never used while building the checks
WORKERS = 3
CHECK_FILES = ("axis", "bars", "checking", "colours", "lines", "ocr", "parsing", "placed", "printed", "schema", "straighten", "summary", "synthetic", "tuning")


# ---------- the checks on their own, without Patram ----------

def code_print() -> str:
    """Changes when a file of the checks changes."""
    text = "".join(Path(f"chhoo/{name}.py").read_text(encoding="utf-8") for name in CHECK_FILES)
    return hashlib.sha256((text + Path("check_synthetic.py").read_text(encoding="utf-8")).encode()).hexdigest()[:16]


def _job(job: tuple[str, int]) -> tuple[str, object]:
    kind, number = job
    if kind == "tuning":
        graph = load_truth()[number]
        doc, page = graph["page"].rsplit("-p", 1)
        plan = json.loads(PAGES.read_text(encoding="utf-8"))
        image = next(render_pages(get_pdf(doc, plan["documents"][doc]), {int(page)}))[1]
        return kind, {"figure": graph["figure"], "page": graph["page"], "crops": try_graph(graph, image, load_ocr())}
    count = count_random if kind == "measured" else count_printed
    return kind, dict(count(GRAPHS_EACH, number, load_ocr())[0])


def recheck() -> None:
    plan = json.loads(PAGES.read_text(encoding="utf-8"))
    for name, document in plan["documents"].items():
        get_pdf(name, document)  # once, before the parallel jobs
    jobs = [("measured", seed) for seed in MEASURED_SEEDS] + [("printed", seed) for seed in PRINTED_SEEDS]
    jobs += [("tuning", number) for number in range(len(load_truth()))]
    found = {"measured": Counter(), "printed": Counter()}
    tuning = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for done, (kind, result) in enumerate(pool.map(_job, jobs), start=1):
            if kind == "tuning":
                tuning.append(result)
            else:
                found[kind].update(result)
            print(f"{done} of {len(jobs)} parts done", file=sys.stderr)
    MEASURED.parent.mkdir(parents=True, exist_ok=True)
    graphs = {"measured": GRAPHS_EACH * len(MEASURED_SEEDS), "printed": GRAPHS_EACH * len(PRINTED_SEEDS)}
    MEASURED.write_text(json.dumps({"code": code_print(), "date": time.strftime("%Y-%m-%d"), "graphs": graphs, **found, "tuning": tuning},
                                   indent=1, ensure_ascii=False), encoding="utf-8")


def _of(counts: dict, part: str, *endings: str) -> str:
    total = sum(counts.get(f"{part}{ending}", 0) for ending in endings)
    return f"{counts.get(f'{part}{endings[0]}', 0)} of {total}"


def check_lines() -> list[str]:
    lines = ["Checks on synthetic graphs with pretend answers. This is not Patram's accuracy."]
    if not MEASURED.exists():
        return [*lines, f"  {MISSING}. Run: python evaluate.py --recheck"]
    saved = json.loads(MEASURED.read_text(encoding="utf-8"))
    m, p = saved["measured"], saved["printed"]
    lines += [f"  Measured on {saved['date']}, on graphs not used to build the checks."]
    if saved["code"] != code_print():
        lines += ["  The checks changed after this. Run: python evaluate.py --recheck"]
    lines += [f"  Pixel measurement, {saved['graphs']['measured']} graphs:"]
    for name, part in (("bars", "bar: "), ("line points", "line: "), ("values covered by ink", "covered: ")):
        lines += [f"    {name}: wrong answers shown {_of(m, part, 'wrong answer SHOWN', 'wrong answer hidden')}, "
                  f"correct answers shown {_of(m, part, 'correct answer shown', 'correct answer hidden')}"]
    wrong = sum(n for name, n in p.items() if "wrong number SHOWN" in name)
    lines += [f"  Printed numbers on graphs without an axis, {saved['graphs']['printed']} graphs:",
              f"    wrong numbers shown {wrong} of {p.get('wrong answers tried', 0)}, correct numbers shown "
              + _of(p, "printed number at the right bar ", "shown", "hidden")]
    if not saved["tuning"]:
        return lines
    lines += ["", "Checks on the 8 graphs of the tuning pages with pretend answers (used to build the checks, not a test result)",
              "  The result can change with the crop, so 5 crops of each graph were tried."]
    known = {graph["figure"]: graph["known_problem"] for graph in load_truth()}
    for graph in saved["tuning"]:
        shown = [crop["measured"] + crop["printed"] for crop in graph["crops"]]
        wrong, tried = (sum(crop[name] for crop in graph["crops"]) for name in ("wrong_shown", "wrong_tried"))
        lines += [f"  {graph['page']}, {graph['figure'][:44]}: {min(shown)} to {max(shown)} of {graph['crops'][0]['values']} correct values shown, "
                  f"{wrong} of {tried} wrong ones shown. {known.get(graph['figure'], '')}".rstrip()]
    return lines


# ---------- Patram's real answers ----------

def _checked(image, raw: str, read_text: ReadText) -> tuple[Value, ...]:
    whole = try_parse(raw)
    return check_graph(image, whole, read_text) if whole else ()


def synthetic_lines(folder: Path, read_text: ReadText) -> list[str]:
    lines = ["Synthetic graphs, answers from Patram (we know the exact values)"]
    rows = load_readings(folder / "synthetic_full.jsonl")
    if not rows:
        return [*lines, f"  {MISSING}"]
    alone = with_checks = Tally()
    for row in rows:
        spec, whole = SPECS[synthetic_number(row) - 1], try_parse(row["raw"])
        one = tally(truth_for(spec, whole), whole.values if whole else {}, _checked(draw_graph(spec), row["raw"], read_text),
                    TOLERANCE_FRACTION * (spec.ticks[-1] - spec.ticks[0]))
        alone, with_checks = alone + one[0], with_checks + one[1]
    return [*lines, f"  {len(rows)} graphs", *compare_lines(alone, with_checks)]


def checks_of(rows: list[dict], read_text: ReadText) -> dict[str, tuple[Value, ...]]:
    """Measure the graphs again on the original pages."""
    plan, checks = json.loads(PAGES.read_text(encoding="utf-8")), {}
    for name, document in plan["documents"].items():
        if own := [row for row in rows if row["pdf_sha256"] == document["sha256"]]:
            checks |= check_rows(get_pdf(name, document), own, read_text)
    return checks


def _labels(folder: Path) -> dict | None:
    path = folder / "graph_labels.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def finding_lines(folder: Path) -> list[str]:
    labels = _labels(folder)
    if labels is None:
        return ["Finding graphs on the 30 test pages", f"  {MISSING}"]
    if not labels["finished"]:
        return count_lines(labels["pages"], load_readings(folder / "readings.areas.jsonl"))
    return ["Finding graphs on the test pages", *(f"  {line}" for line in report(labels["pages"]).splitlines() if line)]


def count_lines(pages: list[dict], areas: list[dict]) -> list[str]:
    """If the boxes were not judged by a person, only the counts can be compared."""
    found = {row["page"]: sum(area["kind"] in GRAPH_KINDS for area in row["areas"]) for row in areas}
    pages = [page for page in pages if page["page"] in found]
    if not pages:
        return ["Finding graphs on the 30 test pages", f"  {MISSING}: no page is labelled"]
    with_graphs, without = [p for p in pages if p["count"]], [p for p in pages if not p["count"]]
    return [f"Finding graphs on {len(pages)} of the 30 test pages. One person counted, nobody judged the boxes, so only counts are compared",
            f"  Graphs counted by the person: {sum(p['count'] for p in pages)}. Graphs found by the computer: {sum(found[p['page']] for p in pages)}",
            f"  Pages with graphs where the computer found at least one: {sum(found[p['page']] > 0 for p in with_graphs)} of {len(with_graphs)}",
            f"  Pages without graphs where the computer found none: {sum(found[p['page']] == 0 for p in without)} of {len(without)}",
            f"  Pages with exactly the same count: {sum(found[p['page']] == p['count'] for p in pages)} of {len(pages)}"]


def _typed_box(page: dict, rows: list[dict]) -> list[int] | None:
    """The box of the typed graph. Without a judged box: use its place on the page, only if the counts are the same."""
    if page["graph"]["box"]:
        return page["graph"]["box"]
    own = sorted(_rows_of_page(rows, page["page"]), key=lambda row: (row["box"][1], row["box"][0]))
    return own[page["graph"]["which"] - 1]["box"] if len(own) == page["count"] else None


def _rows_of_page(rows: list[dict], page_id: str) -> list[dict]:
    return [row for row in rows if row["graph_id"].rsplit("-g", 1)[0] == page_id]


def _shown(tallied: Tally) -> str:
    return f"{tallied.correct} correct and {tallied.wrong} wrong shown, {tallied.hidden} correct hidden"


def real_lines(folder: Path, read_text: ReadText) -> list[str]:
    lines = ["Real graphs on the test pages, true values typed by one person before any answer was seen"]
    labels, readings = _labels(folder), load_readings(folder / "readings.jsonl")
    pages = [page for page in labels["pages"] if page["graph"]] if labels else []
    if not pages or not readings:
        return [*lines, f"  {MISSING}"]
    boxes = {page["page"]: _typed_box(page, readings) for page in pages}
    matched = {name: find_box(_rows_of_page(readings, name), box) if box else None for name, box in boxes.items()}
    checks = checks_of([row for row in matched.values() if row], read_text)
    alone, with_checks, details = Tally(), Tally(), []
    for page in pages:
        row = matched[page["page"]]
        one = score_label(page["graph"], row, checks.get(row["graph_id"], ()) if row else ())
        alone, with_checks = alone + one[0], with_checks + one[1]
        details += [f"  {page['page']}: " + (f"of {one[0].values} values, with our checks {_shown(one[1])}" if row
                                             else "the graph was not found or not read")]
    return [*lines, f"  One graph on each page, {len(pages)} graphs, up to 4 values each. Correct: within 2% of the axis range, "
                    "or exactly the printed number if there is no axis."
            + ("" if labels["finished"] else f" The labels are not finished: {len(labels['pages'])} of 30 pages are typed."),
            *compare_lines(alone, with_checks), "  Every graph:", *(f"  {line}" for line in details)]


def printed_truth_lines(folder: Path, read_text: ReadText) -> list[str]:
    """Every number of the test graphs that print their numbers. Rows and columns are compared by place, and the names were compared by eye."""
    saved = json.loads(PRINTED_TRUTH.read_text(encoding="utf-8"))["graphs"]
    rows = {row["graph_id"]: row for row in load_readings(folder / "readings.jsonl") if row["graph_id"] in saved}
    lines = ["Real graphs on the test pages that print their numbers: every number, exact match",
             "  The true values were typed by an AI assistant (Claude) from the pictures, before it saw these answers. No person has checked them yet."]
    if not rows:
        return [*lines, f"  {MISSING}"]
    checks, count = checks_of(list(rows.values()), read_text), Counter()
    for name, graph in saved.items():
        true = [value for values in graph["series"].values() for value in values]
        whole = try_parse(rows[name]["whole_raw"]) if name in rows else None
        if whole is None or (len(whole.series), len(whole.categories)) != (len(graph["series"]), len(graph["categories"])):
            count["not read"] += len(true)
            continue
        answers = {(v.series, v.category): v for v in checks[name]}
        for number, key in zip(true, [(s, c) for s in whole.series for c in whole.categories]):
            right = whole.values[key] == number
            level = {"accepted": "checked", "printed": "checked", "found": "found"}.get(answers[key].status, "hidden")
            count["alone", right] += 1
            count[level, right] += 1
            if not right:
                lines += [f"  Wrong: {name} {key[0]}, {key[1]}: Patram {whole.values[key]}, true {number}. On our page: {level}."]
    total = sum(len(values) for graph in saved.values() for values in graph["series"].values())
    say = {"alone": "Patram alone", "checked": "On our page, checked (number and place)", "found": "On our page with the warning 'place not checked'",
           "hidden": "Hidden on our page"}
    return [*lines, f"  {len(saved)} graphs, {total} numbers. Not read: {count['not read']}.",
            *(f"  {text}: {count[level, True]} correct, {count[level, False]} wrong" for level, text in say.items())]


def tuning_lines(folder: Path, read_text: ReadText) -> list[str]:
    lines = ["Tuning graphs, answers from Patram (used to build the checks, not a test result)"]
    readings = load_readings(folder / "readings.jsonl")
    if not any(_rows_of_page(readings, graph["page"]) for graph in load_truth()):
        return [*lines, f"  {MISSING}"]
    for graph in load_truth():
        row, truth = find_box(_rows_of_page(readings, graph["page"]), graph["box"]), true_values(graph)
        if row is None:
            lines += [f"  {graph['page']}, {graph['figure'][:44]}: the graph was not found or not read"]
            continue
        whole = try_parse(row["whole_raw"])
        if whole and len(whole.series) == 1 and len({series for series, _ in truth}) == 1:  # one series: no name on the graph, so any name is right
            truth = {(whole.series[0], category): value for (_, category), value in truth.items()}
        allowed = TOLERANCE_FRACTION * (max(graph["ticks"]) - min(graph["ticks"])) if graph["ticks"] else 0.0
        alone, checked = tally(truth, whole.values if whole else {}, checks_of([row], read_text).get(row["graph_id"], ()), allowed)
        lines += [f"  {graph['page']}, {graph['figure'][:44]}: {len(truth)} true values. Patram alone: {alone.correct} correct, {alone.wrong} wrong. "
                  f"With our checks: {_shown(checked)}. {graph['known_problem']}".rstrip()]
    return lines


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print every result")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--recheck", action="store_true", help="test the checks again (some minutes)")
    chosen = parser.parse_args(arguments)
    if chosen.recheck:
        recheck()
    folder, read_text = chosen.results, load_ocr()
    rows = {name: load_readings(folder / f"{name}.jsonl")
            for name in ("damage", "benchmark", "synthetic_full", "synthetic_4bit", "loads", "readings.areas", "readings")}
    parts = (check_lines(), damage_lines(rows["damage"]), finding_lines(folder), real_lines(folder, read_text), printed_truth_lines(folder, read_text), synthetic_lines(folder, read_text),
             tuning_lines(folder, read_text), benchmark_lines(rows["benchmark"]),
             precision_lines(rows["synthetic_full"], rows["synthetic_4bit"], rows["loads"]), speed_lines(rows["readings.areas"], rows["readings"]))
    print("\n\n".join("\n".join(part) for part in parts))


if __name__ == "__main__":
    main()
