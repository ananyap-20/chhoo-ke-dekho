"""Turn a reader's raw text into data. When in doubt, refuse: never guess."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from chhoo.schema import GRAPH_TYPES, Axis

# Plain digits, or commas in Western (1,200) or Indian (1,20,000) style.
_NUMBER = re.compile(r"([+-]?(?:\d{1,3}(?:,\d{2,3})*,\d{3}|\d+)(?:\.\d+)?)\s*(.*)")


class ReadingError(ValueError):
    """The reader's answer cannot be used."""


@dataclass(frozen=True)
class WholeReading:
    graph_type: str
    title: str
    x_axis: Axis
    y_axis: Axis
    series: tuple[str, ...]
    categories: tuple[str, ...]
    values: dict[tuple[str, str], float | None]


def _finite(raw: str | int | float) -> float | None:
    try:
        number = float(raw)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def parse_number(raw: object, unit: str = "") -> float | None:
    """Return a number only if the answer is one clear number, else None."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return _finite(raw)
    if not isinstance(raw, str):
        return None
    text = raw.strip().rstrip(".").replace("\u2212", "-")
    match = _NUMBER.fullmatch(text)
    if not match:
        return None
    number, trailing = match.groups()
    allowed = unit.strip().lower() or "%"
    if trailing and trailing.lower() != allowed:
        return None
    return _finite(number.replace(",", ""))


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _axis(data: object) -> Axis:
    if not isinstance(data, dict):
        return Axis()
    ticks = data.get("ticks")
    numbers = [parse_number(t) for t in ticks] if isinstance(ticks, list) else []
    return Axis(_text(data.get("label")), _text(data.get("unit")),
                tuple(n for n in numbers if n is not None))


def _names(data: dict, key: str) -> tuple[str, ...]:
    raw = data.get(key)
    if not isinstance(raw, list) or not raw:
        raise ReadingError(f"The answer has no list of {key}")
    names = tuple(_text(name) for name in raw)
    if "" in names or len(set(names)) != len(names):
        raise ReadingError(f"The answer has empty or repeated {key}")
    return names


def _no_repeated_keys(pairs: list[tuple[str, object]]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ReadingError("The answer gives the same item twice")
    return data


def _load_json(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ReadingError("The answer is not text")
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end < start:
        raise ReadingError("The answer is not JSON")
    try:
        data = json.loads(raw[start:end + 1], object_pairs_hook=_no_repeated_keys)
        json.dumps(data, ensure_ascii=False).encode("utf-8")  # fails on broken characters
        return data
    except ReadingError:
        raise
    except (ValueError, RecursionError) as error:
        raise ReadingError("The answer is broken JSON") from error


def parse_whole(raw: str) -> WholeReading:
    data = _load_json(raw)
    if data.get("graph_type") not in GRAPH_TYPES:
        raise ReadingError("The graph is not a bar or line graph")
    series, categories = _names(data, "series"), _names(data, "categories")
    y_axis = _axis(data.get("y_axis"))
    table = data.get("values")
    if not isinstance(table, dict) or set(table) != set(series):
        raise ReadingError("The values do not match the series")
    values: dict[tuple[str, str], float | None] = {}
    for name in series:
        row = table[name]
        if not isinstance(row, list) or len(row) != len(categories):
            raise ReadingError("The number of values does not match the categories")
        values.update({(name, c): parse_number(v, y_axis.unit) for c, v in zip(categories, row)})
    return WholeReading(data["graph_type"], _text(data.get("title")), _axis(data.get("x_axis")),
                        y_axis, series, categories, values)
