"""Open-source OCR (RapidOCR, Apache 2.0). It only checks axis numbers and finds printed names. It never supplies a value."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from chhoo.parsing import parse_number

THREADS = 2  # leaves room for other work on a small computer
ENLARGE = 2  # the OCR tool misses small lone numbers and names at normal size


@dataclass(frozen=True)
class Text:
    """Printed text and where it is, in pixels."""
    text: str
    left: float
    top: float
    right: float
    bottom: float

    @property
    def x(self) -> float:
        return (self.left + self.right) / 2

    @property
    def y(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height(self) -> float:
        return self.bottom - self.top


ReadText = Callable[[Image.Image], list[Text]]


def load_ocr() -> ReadText:
    """The model files come inside the package, so nothing is downloaded."""
    from rapidocr import RapidOCR

    engine = RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": THREADS})

    def read_text(image: Image.Image) -> list[Text]:
        found = engine(np.asarray(image.convert("RGB"))[:, :, ::-1], use_cls=False)
        if found.txts is None:
            return []
        return [Text(text, *box.min(axis=0).tolist(), *box.max(axis=0).tolist())
                for text, box in zip(found.txts, found.boxes)]

    return read_text


def plain(name: str) -> str:
    """Letters and digits only, so '20-24' and '20.24' count as the same name."""
    return "".join(letter for letter in name.casefold() if letter.isalnum())


def words(text: Text) -> list[Text]:
    """Split one long text at its spaces. Places are estimated from the letter count."""
    size = (text.right - text.left) / max(1, len(text.text))
    parts, start = [], 0
    for part in text.text.split(" "):
        if part:
            left = text.left + start * size
            parts.append(Text(part, left, text.top, left + len(part) * size, text.bottom))
        start += len(part) + 1
    return parts


def find_name(texts: list[Text], name: str) -> list[Text]:
    """Every place where the name is printed on its own, or as one word of a longer text."""
    whole = [text for text in texts if plain(text.text) == plain(name)]
    return whole or [word for text in texts for word in words(text) if plain(word.text) == plain(name)]


def _overlap(a: Text, b: Text) -> bool:
    return min(a.right, b.right) > max(a.left, b.left) and abs(a.y - b.y) < min(a.height, b.height) / 2


def read_twice(image: Image.Image, read_text: ReadText) -> list[Text]:
    """Texts at normal size, plus the ones found only at double size. Two different numbers at one place: use neither."""
    normal = read_text(image)
    large = image.resize((ENLARGE * image.width, ENLARGE * image.height), Image.Resampling.LANCZOS)
    second = [replace(t, left=t.left / ENLARGE, top=t.top / ENLARGE, right=t.right / ENLARGE, bottom=t.bottom / ENLARGE)
              for t in read_text(large)]

    def differs(text: Text) -> bool:
        return parse_number(text.text) is not None and any(
            _overlap(text, other) and plain(text.text) != plain(other.text) for other in second)
    return [replace(t, text="?") if differs(t) else t for t in normal] + [
        t for t in second if not any(_overlap(t, other) for other in normal)]
