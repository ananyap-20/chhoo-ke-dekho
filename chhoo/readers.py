"""One Reader interface. MockReader is here; PatramReader is in patram_reader.py."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

from PIL import Image

GRAPH_KINDS = ("bar", "line", "marked by hand")

Box = tuple[int, int, int, int]  # left, top, right, bottom in page pixels


class Reader(ABC):
    name: str
    is_mock: bool

    @abstractmethod
    def find_areas(self, page: Image.Image, page_id: str) -> list[dict]:
        """Every picture found on the page: {"box", "kind", ...}. Areas that are not graphs are kept too."""

    @abstractmethod
    def read_whole(self, image: Image.Image, graph_id: str) -> str:
        """The one JSON question: the raw answer for the whole graph."""

    @abstractmethod
    def read_value(self, image: Image.Image, graph_id: str, series: str, category: str) -> str:
        """A direct question about one doubtful bar or point. Only a warning sign, never proof."""

    def marked_areas(self, page_id: str) -> list[dict] | None:
        """Boxes marked by hand for this page. They replace the automatic search."""
        return None

    def details(self) -> dict:
        """Facts about this run, such as the GPU name, saved with every reading."""
        return {}


class MockReader(Reader):
    """Returns saved MOCK answers. It never looks at the image."""

    name = "mock"
    is_mock = True

    def __init__(self, answers_path: Path) -> None:
        self._answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))

    def find_areas(self, page: Image.Image, page_id: str) -> list[dict]:
        return [{"box": box, "kind": "marked by hand"} for box in self._answers["pages"][page_id]]

    def read_whole(self, image: Image.Image, graph_id: str) -> str:
        return self._answers["graphs"][graph_id]["whole"]

    def read_value(self, image: Image.Image, graph_id: str, series: str, category: str) -> str:
        return self._answers["graphs"][graph_id]["direct"][series][category]
