"""About 50 questions from ChartQA (Masry and others, 2022), only bar and line charts.

Licence on the dataset page: GPL-3.0 (checked 27 Dec 2026). We read the questions at run time, straight from the
publisher's file, and keep only right or wrong. No question, answer or picture is copied into this project.
"""
from __future__ import annotations

import io
import json
import random
import urllib.request
import zipfile
from dataclasses import dataclass

from PIL import Image

DATASET, REVISION = "ahmed-masry/ChartQA", "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
LINK = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/ChartQA%20Dataset.zip"
FOLDER = "ChartQA Dataset/test"
KINDS = {"v_bar": "bar", "h_bar": "bar", "line": "line"}
PARTS = ("human", "augmented")  # questions written by people, and questions made from texts by a program
SEED, QUESTIONS = 20261228, 50
ALLOWED_ERROR = 0.05  # the usual rule for ChartQA: a number may be 5% off
ENDING = " Answer with one number, word or short name only."
WAIT_SECONDS, BLOCK = 60, 1 << 16


@dataclass(frozen=True)
class Question:
    id: str
    part: str
    kind: str
    image: Image.Image
    text: str
    label: str


class RemoteFile(io.RawIOBase):
    """Read parts of a large file on the web, so the 875 MB archive is not downloaded."""

    def __init__(self, link: str) -> None:
        with urllib.request.urlopen(urllib.request.Request(link, method="HEAD"), timeout=WAIT_SECONDS) as reply:
            self._size = int(reply.headers["Content-Length"])
        self._link, self._place = link, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._place

    def seek(self, offset: int, whence: int = 0) -> int:
        self._place = offset + (0, self._place, self._size)[whence]
        return self._place

    def readinto(self, buffer) -> int:
        if self._place >= self._size:
            return 0
        last = min(self._size, self._place + len(buffer)) - 1
        request = urllib.request.Request(self._link, headers={"Range": f"bytes={self._place}-{last}"})
        with urllib.request.urlopen(request, timeout=WAIT_SECONDS) as reply:
            if reply.status != 206:
                raise OSError("The server does not send parts of files.")
            content = reply.read()
        buffer[:len(content)] = content
        self._place += len(content)
        return len(content)


def open_archive() -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(LINK), BLOCK))


def choose(archive: zipfile.ZipFile, total: int = QUESTIONS, seed: int = SEED) -> list[Question]:
    """The same questions for the same seed: half from people, half from the program."""
    chosen = []
    for part in PARTS:
        questions = json.loads(archive.read(f"{FOLDER}/test_{part}.json"))
        order = random.Random(f"{seed}-{part}").sample(range(len(questions)), len(questions))
        found = 0
        for number in order:
            if found == total // len(PARTS):
                break
            question = questions[number]
            name = question["imgname"].rsplit(".", 1)[0]
            kind = KINDS.get(json.loads(archive.read(f"{FOLDER}/annotations/{name}.json"))["type"])
            if kind is None:
                continue
            image = Image.open(io.BytesIO(archive.read(f"{FOLDER}/png/{question['imgname']}"))).convert("RGB")
            chosen.append(Question(f"{part}-{number}", part, kind, image, question["query"], str(question["label"])))
            found += 1
    return chosen


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").rstrip("%").strip())
    except ValueError:
        return None


def is_right(raw: str, label: str) -> bool:
    """ChartQA's usual rule: numbers may be 5% off, words must match. Commas, % and a final full stop are ignored."""
    said, wanted = raw.strip().rstrip("."), label.strip().rstrip(".")
    number, true = _number(said), _number(wanted)
    if number is not None and true is not None:
        return abs(number - true) <= ALLOWED_ERROR * abs(true)
    return said.casefold() == wanted.casefold() != ""
