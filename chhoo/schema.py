"""The JSON format for one graph. Bad records cannot be created."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

GRAPH_TYPES = ("bar", "line")
# not_checked: read, but Stage 3 checks have not run.  accepted: passed the checks.
# not_reliable: doubtful, so the number is removed.
# printed: not measured, but the OCR tool and Patram read the same number printed at the same bar or point.
# found: the OCR tool also read this number on the graph, but nothing could check that it belongs to this bar or point.
VALUE_STATUSES = ("not_checked", "accepted", "printed", "found", "not_reliable")
# failed: the whole graph could not be read.
GRAPH_STATUSES = ("not_checked", "checked", "failed")


@dataclass(frozen=True)
class Axis:
    label: str = ""
    unit: str = ""
    ticks: tuple[float, ...] = ()


@dataclass(frozen=True)
class Value:
    series: str
    category: str
    value: float | None
    status: str
    reason: str

    def __post_init__(self) -> None:
        if self.status not in VALUE_STATUSES:
            raise ValueError(f"Unknown value status: {self.status!r}")
        if self.status == "not_reliable":
            if self.value is not None:
                raise ValueError("A not_reliable value must be empty, not a number")
            if not self.reason:
                raise ValueError("A not_reliable value needs a reason")
        elif isinstance(self.value, bool) or not isinstance(self.value, (int, float)) or not math.isfinite(self.value):
            raise ValueError(f"A value with status {self.status} needs a number")
        elif self.status in ("printed", "found") and not self.reason:
            raise ValueError(f"A {self.status} value needs a reason")

    @property
    def is_confirmed(self) -> bool:
        """The number and its place passed a check."""
        return self.status in ("accepted", "printed")

    @property
    def is_shown(self) -> bool:
        """The page gives this number, with a warning if its place is not checked."""
        return self.is_confirmed or self.status == "found"


@dataclass(frozen=True)
class GraphRecord:
    id: str
    source_link: str
    page: int
    graph_type: str | None
    title: str
    x_axis: Axis
    y_axis: Axis
    series: tuple[str, ...]
    categories: tuple[str, ...]
    values: tuple[Value, ...]
    status: str
    reason: str
    is_mock: bool

    def __post_init__(self) -> None:
        if self.status not in GRAPH_STATUSES:
            raise ValueError(f"Unknown graph status: {self.status!r}")
        if self.status == "failed":
            if self.values or not self.reason:
                raise ValueError("A failed graph needs a reason and must have no values")
            return
        if self.graph_type not in GRAPH_TYPES:
            raise ValueError(f"Unsupported graph type: {self.graph_type!r}")
        expected = sorted((s, c) for s in self.series for c in self.categories)
        if not expected or len(set(expected)) != len(expected) or sorted((v.series, v.category) for v in self.values) != expected:
            raise ValueError("Need exactly one value for every series and category")
        if self.status == "checked" and any(v.status == "not_checked" for v in self.values):
            raise ValueError("A checked graph cannot contain unchecked values")


def record_to_dict(record: GraphRecord) -> dict:
    return asdict(record)


def _axis_from_dict(data: dict) -> Axis:
    return Axis(data["label"], data["unit"], tuple(data["ticks"]))


def record_from_dict(data: dict) -> GraphRecord:
    return GraphRecord(**{
        **data,
        "x_axis": _axis_from_dict(data["x_axis"]),
        "y_axis": _axis_from_dict(data["y_axis"]),
        "series": tuple(data["series"]),
        "categories": tuple(data["categories"]),
        "values": tuple(Value(**value) for value in data["values"]),
    })
