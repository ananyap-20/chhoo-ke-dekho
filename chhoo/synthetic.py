"""Draw SYNTHETIC graphs with known, invented values, and put them in a PDF."""
from __future__ import annotations

import io
import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle
from PIL import Image, ImageDraw, ImageFont

from chhoo.pipeline import PAGE_DPI
from chhoo.straighten import rotate

NOTE = "SYNTHETIC: all values are invented for testing. This is not real-world data."
FIGURE_INCHES = (6.4, 4.4)
PAGE_SIZE = (1240, 1754)  # A4 at 150 dpi
GRAPH_POSITION = (140, 300)
BLUR_SIGMA = 2.0
GROUP_WIDTH = 0.7
INK_WIDTH = 1.25  # ink width as a multiple of the bar width
COLOURS = ("#4477aa", "#ddaa33")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri")


@dataclass(frozen=True)
class Ink:
    """A blob drawn over one bar, from `low` to `high` on the value axis."""
    series: str
    category: str
    low: float
    high: float
    shape: str = "ellipse"
    same_colour_as_bar: bool = False


@dataclass(frozen=True)
class Style:
    colours: tuple[str, ...] = COLOURS
    outline: bool = True
    grid: bool = True
    font_size: float = 10
    inches: tuple[float, float] = FIGURE_INCHES
    background: str = "white"
    value_axis: bool = True  # False: no numbers on the value axis, as in many government reports


@dataclass(frozen=True)
class Spec:
    graph_type: str
    title: str
    x_label: str
    y_label: str
    unit: str
    ticks: tuple[float, ...]
    categories: tuple[str, ...]
    values: dict[str, tuple[float, ...]]
    kinds: tuple[str, ...]
    ink: Ink | None = None
    tilt: float = 0  # degrees anticlockwise
    style: Style = Style()


# The graph from the real Patram test on 26 Dec 2026, redrawn from its values.
# The original image is gone, so the size and place of the ink are our guess.
LITERACY = Spec("bar", "Literacy Rate in a State", "Census year", "Literacy rate", "%",
                tuple(range(0, 91, 10)), ("1981", "1991", "2001", "2011"),
                {"Boys": (47, 58, 71, 77), "Girls": (23, 31, 46, 62)}, ("unlabelled", "double-bar"))
LITERACY_INK = Ink("Girls", "2001", 30, 58)

SPECS: tuple[Spec, ...] = (
    Spec("bar", "Rainfall in a town", "Month", "Rainfall", "mm", (0, 20, 40, 60, 80, 100), MONTHS,
         {"Rainfall": (12, 18, 35, 47, 64, 91)}, ("labelled",)),
    Spec("bar", "Students in each class", "Class", "Students", "", (0, 10, 20, 30, 40, 50),
         ("VI", "VII", "VIII", "IX", "X"), {"Students": (42, 38, 45, 31, 27)}, ("unlabelled",)),
    Spec("bar", "Wheat harvest", "Year", "Harvest", "tonnes", (0, 1, 2, 3, 4, 5),
         ("2019", "2020", "2021", "2022"), {"Harvest": (2.4, 3.1, 2.8, 4.3)}, ("labelled", "decimals")),
    Spec("bar", "Literacy rate", "District", "Literacy", "%", (50, 60, 70, 80, 90, 100),
         ("A", "B", "C", "D"), {"Literacy": (68, 74, 81, 93)}, ("unlabelled", "axis-not-from-zero")),
    Spec("line", "Temperature in a week", "Day", "Temperature", "°C", (0, 10, 20, 30, 40), DAYS,
         {"Temperature": (22, 25, 31, 28, 24)}, ("labelled", "line")),
    Spec("line", "Height of a plant", "Week", "Height", "cm", (0, 5, 10, 15, 20, 25),
         ("1", "2", "3", "4", "5", "6"), {"Height": (3, 6, 10, 15, 19, 22)}, ("unlabelled", "line")),
    Spec("line", "Runs in two matches", "Overs", "Runs", "", (0, 50, 100, 150, 200),
         ("5", "10", "15", "20"), {"Team A": (38, 85, 120, 176), "Team B": (45, 72, 134, 158)},
         ("unlabelled", "line", "double-line")),
    Spec("bar", "Boys and girls in a school", "Year", "Children", "", (0, 100, 200, 300, 400),
         ("2021", "2022", "2023"), {"Boys": (210, 245, 280), "Girls": (190, 255, 310)},
         ("labelled", "double-bar")),
    Spec("bar", "Rice and wheat sold", "Month", "Sales", "kg", (0, 20, 40, 60, 80), MONTHS[:4],
         {"Rice": (55, 48, 62, 70), "Wheat": (33, 41, 37, 52)}, ("unlabelled", "double-bar")),
    Spec("bar", "Favourite sport", "Sport", "Votes", "", (0, 5, 10, 15, 20, 25),
         ("Cricket", "Football", "Kabaddi", "Hockey"), {"Votes": (23, 14, 18, 9)},
         ("labelled", "tilted"), tilt=3),
    Spec("line", "Water level in a tank", "Hour", "Level", "cm", (0, 20, 40, 60, 80, 100),
         ("1", "2", "3", "4", "5"), {"Level": (90, 74, 55, 41, 22)}, ("unlabelled", "line", "tilted"),
         tilt=3),
    Spec("bar", "Trees planted", "Year", "Trees", "", (0, 50, 100, 150, 200, 250),
         ("2020", "2021", "2022", "2023"), {"Trees": (120, 165, 140, 230)}, ("labelled", "blurred")),
    Spec("line", "Winter night temperature", "Night", "Temperature", "°C", (-10, -5, 0, 5, 10), DAYS,
         {"Temperature": (4, 1, -3, -6, 2)}, ("unlabelled", "line", "blurred", "negative")),
    Spec("bar", "Books read in a week", "Day", "Books", "", (0, 2, 4, 6, 8, 10), DAYS,
         {"Books read": (4, 7, 5, 8, 6)}, ("labelled", "ink"),
         ink=Ink("Books read", "Thu", 1, 9.8, shape="rectangle")),
    # The same graph with one kind of damage at a time, then together.
    LITERACY,
    replace(LITERACY, kinds=(*LITERACY.kinds, "tilted"), tilt=2),
    replace(LITERACY, kinds=(*LITERACY.kinds, "blurred")),
    replace(LITERACY, kinds=(*LITERACY.kinds, "tilted", "blurred", "ink"), tilt=2, ink=LITERACY_INK),
    replace(LITERACY, kinds=(*LITERACY.kinds, "ink", "same-colour-ink"),
            ink=replace(LITERACY_INK, same_colour_as_bar=True)),
)


def _bar_offset(spec: Spec, index: int) -> float:
    return (index - (len(spec.values) - 1) / 2) * GROUP_WIDTH / len(spec.values)


def _draw_bars(ax, spec: Spec, printed: dict[str, tuple[float, ...]]) -> None:
    width = GROUP_WIDTH / len(spec.values)
    base = min(spec.ticks)
    for index, (name, row) in enumerate(spec.values.items()):
        heights = [value - base for value in row]
        positions = np.arange(len(row)) + _bar_offset(spec, index)
        bars = ax.bar(positions, heights, width, bottom=base, label=name, color=spec.style.colours[index],
                      edgecolor="black" if spec.style.outline else None)
        if "labelled" in spec.kinds:
            ax.bar_label(bars, labels=[f"{v:g}" for v in printed[name]], padding=2)


def _draw_lines(ax, spec: Spec, printed: dict[str, tuple[float, ...]]) -> None:
    for index, (name, row) in enumerate(spec.values.items()):
        ax.plot(range(len(row)), row, marker="o", label=name, color=spec.style.colours[index])
        if "labelled" in spec.kinds:
            for x, value in enumerate(row):
                ax.annotate(f"{printed[name][x]:g}", (x, value), xytext=(0, 7), textcoords="offset points", ha="center")


def _cover_with_ink(ax, spec: Spec, ink: Ink) -> None:
    index = list(spec.values).index(ink.series)
    x = spec.categories.index(ink.category) + _bar_offset(spec, index)
    width, height = INK_WIDTH * GROUP_WIDTH / len(spec.values), ink.high - ink.low
    colour = spec.style.colours[index] if ink.same_colour_as_bar else "black"
    if ink.shape == "ellipse":
        patch = Ellipse((x, (ink.low + ink.high) / 2), width, height, color=colour, zorder=10)
    else:
        patch = Rectangle((x - width / 2, ink.low), width, height, color=colour, zorder=10)
    ax.add_patch(patch)


def truth_of(spec: Spec) -> dict[Key, float]:
    return {(s, c): v for s, row in spec.values.items() for c, v in zip(spec.categories, row)}


def draw_graph(spec: Spec, printed: dict[str, tuple[float, ...]] | None = None) -> Image.Image:
    """printed: other numbers to print at the bars, for tests with labels at the wrong place."""
    with matplotlib.rc_context({**matplotlib.rcParamsDefault, "font.size": spec.style.font_size}):
        figure = Figure(figsize=spec.style.inches, dpi=PAGE_DPI, layout="constrained")
        ax = figure.subplots()
        ax.set_facecolor(spec.style.background)
        (_draw_bars if spec.graph_type == "bar" else _draw_lines)(ax, spec, printed or spec.values)
        ax.set_title(spec.title)
        ax.set_xlabel(spec.x_label)
        ax.set_ylabel(f"{spec.y_label} ({spec.unit})" if spec.unit else spec.y_label)
        ax.set_xticks(range(len(spec.categories)), spec.categories)
        ax.set_yticks(spec.ticks if spec.style.value_axis else [])
        ax.set_ylim(min(spec.ticks), max(spec.ticks))
        if spec.style.grid:
            ax.grid(axis="y", alpha=0.4)
        ax.set_axisbelow(True)
        if len(spec.values) > 1:
            ax.legend(loc="upper left")
        if spec.ink:
            _cover_with_ink(ax, spec, spec.ink)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=PAGE_DPI)
    return _damage(Image.open(buffer).convert("RGB"), spec)


def _damage(image: Image.Image, spec: Spec) -> Image.Image:
    turned = rotate(image, spec.tilt) if spec.tilt else image
    if "blurred" not in spec.kinds:
        return turned
    return Image.fromarray(cv2.GaussianBlur(np.asarray(turned), (0, 0), BLUR_SIGMA))


def _make_page(graph: Image.Image, number: int) -> Image.Image:
    page = Image.new("RGB", PAGE_SIZE, "white")
    page.paste(graph, GRAPH_POSITION)
    draw = ImageDraw.Draw(page)
    draw.text((140, 140), f"SYNTHETIC test page {number}. Invented values.", fill="black",
              font=ImageFont.load_default(28))
    return page


def _truth_entry(spec: Spec, image: Image.Image) -> dict:
    left, top = GRAPH_POSITION
    hidden = [[spec.ink.series, spec.ink.category]] if spec.ink else []
    return {
        "graph_type": spec.graph_type, "title": spec.title,
        "x_axis": {"label": spec.x_label, "unit": ""},
        "y_axis": {"label": spec.y_label, "unit": spec.unit, "ticks": list(spec.ticks)},
        "series": list(spec.values), "categories": list(spec.categories),
        "values": {name: list(row) for name, row in spec.values.items()},
        "kinds": list(spec.kinds), "tilt": spec.tilt, "unreadable": hidden,
        "box": [left, top, left + image.width, top + image.height],
    }


def make_synthetic(folder: Path, specs: tuple[Spec, ...] = SPECS) -> dict:
    """Write one PNG per graph, synthetic.pdf and truth.json. Return the truth."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pages, graphs = [], {}
    for number, spec in enumerate(specs, start=1):
        graph_id = f"synthetic-p{number:03d}-g1"
        image = draw_graph(spec)
        image.save(folder / f"{graph_id}.png")
        pages.append(_make_page(image, number))
        graphs[graph_id] = _truth_entry(spec, image)
    pages[0].save(folder / "synthetic.pdf", save_all=True, append_images=pages[1:], resolution=PAGE_DPI)
    truth = {"note": NOTE, "graphs": graphs}
    (folder / "truth.json").write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
    return truth
