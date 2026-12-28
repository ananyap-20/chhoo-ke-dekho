"""Plain-code summaries. A fact is stated only if no unknown value could make it wrong."""
from __future__ import annotations

from itertools import pairwise

from chhoo.schema import GraphRecord, Value

TOLERANCE_FRACTION = 0.02  # accepted values may be wrong by this part of the axis range


def _missing(values: tuple[Value, ...]) -> int:
    return sum(not value.is_shown for value in values)


def _all_printed(values: tuple[Value, ...]) -> bool:
    """Printed numbers are exact, also if their place is not checked."""
    return all(value.status in ("printed", "found") for value in values)


def _and(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _checked_part(record: GraphRecord) -> str:
    """How sure the numbers are. A printed number is never called checked."""
    total, missing = len(record.values), _missing(record.values)
    printed = sum(value.status == "printed" for value in record.values)
    found = sum(value.status == "found" for value in record.values)
    checked = total - missing - printed - found
    if missing == total:
        return f"but none of the {total} values could be checked"
    if checked == total:
        return f"and all {total} values were checked"
    if printed == total:
        return f"and all {total} values are printed on the graph, not measured"
    if found == total:
        return f"and all {total} values were found on the graph, but nobody checked if they are at the right place"
    if not printed and not found:
        return f"but {missing} of {total} values could not be checked"
    parts = [f"{checked} {'was' if checked == 1 else 'were'} checked"] if checked else []
    parts += [f"{printed} {'is' if printed == 1 else 'are'} printed on the graph, not measured"] if printed else []
    parts += [f"{found} {'was' if found == 1 else 'were'} found on the graph, but the place was not checked"] if found else []
    parts += [f"{missing} could not be checked"] if missing else []
    return f"and of its {total} values " + (", ".join(parts[:-1]) + f", and {parts[-1]}" if len(parts) > 1 else parts[0])


def summary_sentence(record: GraphRecord) -> str:
    subject = record.title or record.y_axis.label or "unnamed data"
    names = f" for {_and(list(record.series))}" if len(record.series) > 1 else ""
    first, last = record.categories[0], record.categories[-1]
    span = f", from {first} to {last}" if first != last else ""
    return f"This {record.graph_type} graph shows {subject}{names}{span}, {_checked_part(record)}."


def _smallest_sure_gap(record: GraphRecord) -> float | None:
    """Two measured values can each be off by the tolerance, so they must differ by twice that."""
    ticks = record.y_axis.ticks
    return 2 * TOLERANCE_FRACTION * (max(ticks) - min(ticks)) if len(ticks) > 1 else None


def _extreme(values: tuple[Value, ...], gap: float, unit: str, highest: bool) -> str:
    """gap 0 means the numbers are printed, so they are exact."""
    word, pick = ("highest", max) if highest else ("lowest", min)
    best = pick(value.value for value in values)
    close = [value.category for value in values if abs(value.value - best) <= gap]
    if len(close) == 1 or gap == 0:
        return f"{word.capitalize()}: {_and(close)}, {'about ' if gap else ''}{best:.15g}{f' {unit}' if unit else ''}."
    return f"{_and(close)} are too close to say which is {word}."


def _is_ordered(record: GraphRecord) -> bool:
    if record.graph_type == "line":
        return True
    if not all(category.isdecimal() for category in record.categories):
        return False
    return all(int(a) < int(b) for a, b in pairwise(record.categories))


def _trend(values: tuple[Value, ...], gap: float) -> str:
    steps = [b.value - a.value for a, b in pairwise(values)]
    rises, falls = [step > gap for step in steps], [step < -gap for step in steps]
    if all(rises):
        return "It rises at every step."
    if all(falls):
        return "It falls at every step."
    if any(rises) and any(falls):
        return "It goes up and down."
    return "Some changes are too small to be sure of the trend."


def _series_facts(record: GraphRecord, series: str) -> str:
    by_category = {value.category: value for value in record.values if value.series == series}
    values = tuple(by_category[category] for category in record.categories)  # order matters for the trend
    gap = 0.0 if _all_printed(values) else _smallest_sure_gap(record)
    if _missing(values):
        return ("The highest, the lowest and the trend are not given, "
                "because some values could not be checked.")
    if gap is None or len(values) < 2:
        return "The highest, the lowest and the trend are not given."
    unit = record.y_axis.unit
    facts = [_extreme(values, gap, unit, highest=True), _extreme(values, gap, unit, highest=False)]
    warning = ["This is right only if the AI put every number at the right place."] if any(v.status == "found" for v in values) else []
    return " ".join([*facts, *([_trend(values, gap)] if _is_ordered(record) else []), *warning])


def key_facts(record: GraphRecord) -> list[str]:
    """One text per series. A missing value only hides the facts of its own series."""
    if len(record.series) == 1:
        return [_series_facts(record, record.series[0])]
    return [f"{series}. {_series_facts(record, series)}" for series in record.series]
