"""Make kaggle/final_run_cell.py from the project files: python build_final_cell.py

Kaggle gets one cell to paste, so the cell carries the project's own files inside. Do not edit the cell by hand.
"""
from __future__ import annotations

import re
from pathlib import Path

CELL = Path("kaggle/final_run_cell.py")
TEMPLATE = Path("kaggle/final_run_template.py")
START = ("gpu_run", "results")
PLAN = "data/graph_test_pages.json"
AREAS = "data/observed/graph_areas_2026-12-27.jsonl"  # real results of find_graphs_cell.py
QUOTES = "'''"


def needed_modules(start: tuple[str, ...] = START) -> list[str]:
    """The start files and every project file they import."""
    found, waiting = set(), list(start)
    while waiting:
        name = waiting.pop()
        if name in found:
            continue
        found.add(name)
        text = Path(f"chhoo/{name}.py").read_text(encoding="utf-8")
        waiting += re.findall(r"^\s*from chhoo\.(\w+) import", text, re.M)
        waiting += [part.strip() for line in re.findall(r"^\s*from chhoo import (.+)$", text, re.M) for part in line.split(",")]
    return sorted(found)


def _quoted(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8")
    if QUOTES in text or text.endswith("\\"):
        raise ValueError(f"{path} cannot be put inside the cell")
    return f"FILES[{path!r}] = r{QUOTES}{text}{QUOTES}\n"


def build() -> str:
    files = "".join(_quoted(path) for path in (*(f"chhoo/{name}.py" for name in needed_modules()), PLAN, AREAS))
    return TEMPLATE.read_text(encoding="utf-8").replace("# __FILES__\n", files)


if __name__ == "__main__":
    CELL.write_text(build(), encoding="utf-8", newline="\n")
    print(f"Wrote {CELL}")
