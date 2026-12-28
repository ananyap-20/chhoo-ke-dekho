"""The upload website with MOCK readers. No GPU."""
import io
import json
import re
import time

import pytest

from chhoo.pipeline import read_pdf
from chhoo.readers import MockReader
from website import Library, make_app

ANSWERS = "data/mock/answers.json"
LINK = "synthetic:generated-by-this-repo"


@pytest.fixture
def library(tmp_path, small_pdf, read_text):
    folder = tmp_path / "saved"
    folder.mkdir()
    read_pdf(small_pdf, LINK, MockReader(ANSWERS), folder / "book.jsonl")
    return Library(folder, reader=None, read_text=read_text)


@pytest.fixture
def client(library, tmp_path):
    app = make_app(library, tmp_path / "work")
    app.testing = True
    return app.test_client()


def upload(client, content, name="book.pdf", **options):
    return client.post("/upload", data={"pdf": (io.BytesIO(content), name)}, **options)


def finished(client, place, seconds=90):
    for _ in range(seconds * 5):
        state = client.get(f"{place}/state").get_json()
        if state["state"] in ("ready", "failed"):
            return state
        time.sleep(0.2)
    raise AssertionError("The job did not finish")


def test_a_pdf_goes_in_and_a_checked_page_comes_out(client, small_pdf):
    reply = upload(client, small_pdf.read_bytes())
    assert reply.status_code == 303
    place = reply.headers["Location"]
    assert finished(client, place)["state"] == "ready"
    html = client.get(f"{place}/page").get_data(as_text=True)
    assert "MOCK" in html and html.count("<table>") == 6 and "about 12" in html
    waiting = client.get(place).get_data(as_text=True)
    assert "Open the page" in waiting


def test_a_pdf_that_nobody_read_yet_is_explained_and_gives_no_numbers(client, synthetic):
    place = upload(client, (synthetic[0] / "synthetic.pdf").read_bytes()).headers["Location"]
    state = finished(client, place)
    assert state["state"] == "failed" and "graphics card" in state["message"]
    assert client.get(f"{place}/page").status_code == 404


@pytest.mark.parametrize("content, text", [(b"", "choose a PDF"), (b"GIF89a not a pdf", "not a PDF")])
def test_wrong_files_are_refused_in_simple_words(client, content, text):
    reply = upload(client, content, "x.pdf" if content else "")
    page = reply.get_data(as_text=True)
    assert reply.status_code == 400 and text in page and 'role="alert"' in page


def test_a_broken_pdf_fails_with_a_message_and_not_a_crash(client):
    place = upload(client, b"%PDF-1.7 broken").headers["Location"]
    state = finished(client, place)
    assert state["state"] == "failed" and "Traceback" not in json.dumps(state)


def test_a_file_that_is_too_large_is_refused(library, tmp_path):
    app = make_app(library, tmp_path / "work", max_bytes=2000)
    reply = upload(app.test_client(), b"%PDF-" + b"x" * 5000)
    assert reply.status_code == 413 and "too large" in reply.get_data(as_text=True)


def test_other_sites_cannot_send_files_and_unknown_jobs_are_not_found(client, small_pdf):
    reply = upload(client, small_pdf.read_bytes(), headers={"Origin": "https://evil.example"})
    assert reply.status_code == 403
    for path in ("/job/nothing", "/job/..%2f..%2fetc", "/job/nothing/page"):
        assert client.get(path).status_code == 404


def test_a_real_browser_can_send_our_own_form(client, small_pdf):
    """With "no-referrer" a browser sends "Origin: null", and our own upload would be refused."""
    assert client.get("/").headers["Referrer-Policy"] == "same-origin"
    reply = upload(client, small_pdf.read_bytes(), headers={"Origin": "http://localhost"})
    assert reply.status_code == 303
    finished(client, reply.headers["Location"])


def test_the_uploaded_pdf_is_deleted_after_reading(client, small_pdf, tmp_path):
    place = upload(client, small_pdf.read_bytes()).headers["Location"]
    finished(client, place)
    time.sleep(0.3)
    assert list((tmp_path / "work").rglob("*.pdf")) == []


def test_the_form_works_for_a_screen_reader(client):
    html = client.get("/").get_data(as_text=True)
    assert '<label for="pdf">' in html and re.search(r'<input[^>]*id="pdf"', html)
    assert '<html lang="en">' in html and html.count("<h1") == 1
    assert client.get("/").headers["Content-Security-Policy"]


def test_the_wait_page_speaks_changes_and_works_without_script(library, tmp_path, small_pdf):
    client = make_app(library, tmp_path / "work").test_client()
    place = upload(client, small_pdf.read_bytes()).headers["Location"]
    html = client.get(place).get_data(as_text=True)
    assert 'role="status"' in html
    finished(client, place)


def test_a_live_reader_is_used_when_there_is_one(tmp_path, small_pdf, read_text):
    empty = tmp_path / "none"
    empty.mkdir()
    app = make_app(Library(empty, reader=MockReader(ANSWERS), read_text=read_text), tmp_path / "work")
    client = app.test_client()
    # MockReader knows its pages by the name of the synthetic PDF, so the saved name must be kept.
    place = upload(client, small_pdf.read_bytes(), "synthetic.pdf").headers["Location"]
    assert finished(client, place)["state"] == "ready"
