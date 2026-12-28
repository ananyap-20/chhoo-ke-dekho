import pytest

from chhoo.ocr import load_ocr
from chhoo.synthetic import SPECS, make_synthetic


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """All synthetic graphs: (folder, truth)."""
    folder = tmp_path_factory.mktemp("synthetic")
    return folder, make_synthetic(folder)


@pytest.fixture(scope="session")
def small_pdf(tmp_path_factory):
    """Only the first 6 graphs, so the save and resume tests stay fast."""
    folder = tmp_path_factory.mktemp("small")
    make_synthetic(folder, SPECS[:6])
    return folder / "synthetic.pdf"


@pytest.fixture(scope="session")
def read_text():
    """The real OCR tool. Answers for the same picture are kept, so the tests stay fast."""
    engine, seen = load_ocr(), {}

    def read(image):
        key = (image.size, image.tobytes())
        if key not in seen:
            seen[key] = engine(image)
        return seen[key]
    return read
