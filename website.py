"""PDF in, accessible page out: python website.py

With a graphics card and HF_TOKEN in the environment, Patram reads the PDF here.
Without one, the website shows only PDFs that were read before (folder results/). It never guesses.
"""
from __future__ import annotations

import argparse
import logging
import os
import secrets
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, Response, abort, jsonify, redirect, request
from pypdfium2 import PdfiumError
from werkzeug.utils import secure_filename

from chhoo.ocr import ReadText, load_ocr
from chhoo.pipeline import areas_path, build_records, check_rows, fingerprint, load_readings, read_pdf
from chhoo.readers import MockReader, Reader
from chhoo.site import html_page, render_page

MAX_BYTES = 80 * 1024 * 1024
MAX_WAITING, MAX_KEPT = 5, 30  # jobs
NO_READER = ("Nobody has read this PDF yet. Patram needs a graphics card, and this computer does not have one. "
             "Read the PDF on a computer with a graphics card first.")
POLL_SCRIPT = """<script nonce="{nonce}">
const status = document.getElementById("status"), link = document.getElementById("open");
async function look() {{
  try {{
    const job = await (await fetch(location.pathname + "/state")).json();
    if (status.textContent !== job.message) status.textContent = job.message;
    if (job.state === "ready") link.hidden = false;
    else if (job.state !== "failed") setTimeout(look, 3000);
  }} catch (error) {{ setTimeout(look, 6000); }}
}}
look();
</script>
"""


class CannotRead(Exception):
    """A problem to explain to the user in simple words."""


class Library:
    """Readings saved before, and a live reader if there is a graphics card."""

    def __init__(self, folder: Path, reader: Reader | None, read_text: ReadText) -> None:
        self._folder, self._reader, self._read_text = Path(folder), reader, read_text

    def _saved(self, sha: str) -> tuple[list[dict], list[dict]]:
        """(readings, areas) of this PDF from every file in the folder."""
        files = sorted(self._folder.rglob("*.jsonl"))
        areas = [row for path in files if path.name.endswith(".areas.jsonl") for row in load_readings(path)]
        rows = [row for path in files if not path.name.endswith(".areas.jsonl") for row in load_readings(path)]
        return ([row for row in rows if row.get("pdf_sha256") == sha and "whole_raw" in row],
                [row for row in areas if row.get("pdf_sha256") == sha])

    def make_page(self, pdf: Path, title: str, tell: Callable[[str], None]) -> str:
        sha = fingerprint(pdf)
        rows, areas = self._saved(sha)
        if self._reader:
            out = self._folder / f"{sha}.jsonl"
            if out.exists() or not (rows or areas):
                read_pdf(pdf, f"Uploaded file {title}", self._reader, out, straighten_first=True,
                         on_page=lambda number: tell(f"Patram is reading page {number}."))
                rows, areas = load_readings(out), load_readings(areas_path(out))
        if not rows and not areas:
            raise CannotRead(NO_READER)
        tell("Measuring the graphs.")
        rows = sorted(rows, key=lambda row: (row["page"], row["graph_id"]))
        records = build_records(rows, check_rows(pdf, rows, self._read_text))
        pages = sorted({int(row["page"].rsplit("-p", 1)[1]) for row in areas})
        unclear = sorted({int(row["page"].rsplit("-p", 1)[1]) for row in areas for a in row["areas"] if a["kind"] == "unclear"})
        partial = any(row.get("part_of_pdf") for row in areas)
        return render_page(records, f"Graphs from {title}", pages if partial else None, unclear)


@dataclass(frozen=True)
class Job:
    state: str
    message: str
    html: str = ""


class Jobs:
    """One PDF at a time. The PDF is deleted when its job ends."""

    def __init__(self, library: Library, work: Path) -> None:
        self._library, self._work, self._jobs = library, Path(work), {}
        self._worker = ThreadPoolExecutor(max_workers=1)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def is_full(self) -> bool:
        return sum(job.state == "working" for job in self._jobs.values()) >= MAX_WAITING

    def add(self, upload) -> str:
        job_id = secrets.token_urlsafe(12)
        folder = self._work / job_id
        folder.mkdir(parents=True)
        path = folder / (Path(secure_filename(upload.filename or "")).stem[:60] + ".pdf")
        upload.save(path)
        for old in list(self._jobs)[:max(0, len(self._jobs) - MAX_KEPT + 1)]:
            if self._jobs[old].state != "working":
                del self._jobs[old]
        self._jobs[job_id] = Job("working", "Waiting to start.")
        self._worker.submit(self._run, job_id, path)
        return job_id

    def _run(self, job_id: str, path: Path) -> None:
        def tell(message: str) -> None:
            self._jobs[job_id] = replace(self._jobs[job_id], message=message)
        try:
            html = self._library.make_page(path, path.stem.replace("_", " "), tell)
            done = Job("ready", "Ready. Use the link Open the page.", html)
        except CannotRead as error:
            done = Job("failed", str(error))
        except PdfiumError:
            done = Job("failed", "This PDF is damaged or locked, so it could not be opened.")
        except Exception:
            logging.exception("Job failed")
            done = Job("failed", "Something went wrong. Please try again.")
        finally:
            shutil.rmtree(path.parent, ignore_errors=True)
        self._jobs[job_id] = done


def _form(problem: str = "") -> str:
    alert = f'<p role="alert"><strong>{escape(problem)}</strong></p>\n' if problem else ""
    return html_page("Hear The Graph: read the graphs in a PDF", f"""<h1>Read the graphs in a PDF</h1>
{alert}<p>Choose a PDF. You get one page with a summary, key facts and a table for every bar graph and line graph.
A number that could not be checked is left out, and the page says so.</p>
<form action="/upload" method="post" enctype="multipart/form-data">
<p><label for="pdf">PDF file, up to {MAX_BYTES // 1024**2} MB</label><br>
<input id="pdf" name="pdf" type="file" accept="application/pdf,.pdf" required></p>
<p><button type="submit">Read the graphs</button></p>
</form>""")


def make_app(library: Library, work: Path, max_bytes: int = MAX_BYTES) -> Flask:
    app, jobs = Flask(__name__), Jobs(library, work)
    app.config["MAX_CONTENT_LENGTH"] = max_bytes

    def job_or_404(job_id: str) -> Job:
        return jobs.get(job_id) or abort(404)

    def safe(html: str, status: int = 200, script: str = "'none'") -> Response:
        reply = Response(html, status, mimetype="text/html")
        reply.headers["Content-Security-Policy"] = (
            f"default-src 'none'; style-src 'unsafe-inline'; script-src {script}; connect-src 'self'; "
            "form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
        reply.headers["X-Content-Type-Options"] = "nosniff"
        reply.headers["Referrer-Policy"] = "same-origin"  # with "no-referrer" browsers hide the Origin of our own form
        return reply

    @app.get("/")
    def home():
        return safe(_form())

    @app.post("/upload")
    def upload():
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            abort(403)
        file = request.files.get("pdf")
        if not file or not file.filename:
            return safe(_form("Please choose a PDF first."), 400)
        start = file.stream.read(5)
        file.stream.seek(0)
        if start != b"%PDF-":
            return safe(_form("This file is not a PDF. Please choose a PDF."), 400)
        if jobs.is_full():
            return safe(_form("Many PDFs are waiting. Please try again in a few minutes."), 503)
        return redirect(f"/job/{jobs.add(file)}", 303)

    @app.get("/job/<job_id>")
    def wait(job_id: str):
        job, nonce = job_or_404(job_id), secrets.token_urlsafe(12)
        hidden = "" if job.state == "ready" else " hidden"
        body = (f'<h1>Reading your PDF</h1>\n<p id="status" role="status">{escape(job.message)}</p>\n'
                f'<p><a class="button" id="open" href="/job/{escape(job_id)}/page"{hidden}>Open the page</a></p>\n'
                f'<noscript><p><a href="/job/{escape(job_id)}">Check again</a></p></noscript>\n'
                '<p><a class="button" href="/">Read another PDF</a></p>')
        return safe(html_page("Reading your PDF", body, POLL_SCRIPT.format(nonce=nonce)), script=f"'nonce-{nonce}'")

    @app.get("/job/<job_id>/state")
    def state(job_id: str):
        job = job_or_404(job_id)
        return jsonify(state=job.state, message=job.message)

    @app.get("/job/<job_id>/page")
    def page(job_id: str):
        return safe(job_or_404(job_id).html or abort(404))

    @app.errorhandler(413)
    def too_large(_):
        return safe(_form("This file is too large."), 413)
    return app


def live_reader() -> Reader | None:  # pragma: no cover - needs a GPU
    """Patram and Heron if this computer can run them, else None."""
    try:
        import torch
    except ImportError:
        return None
    token = os.environ.get("HF_TOKEN")
    if not torch.cuda.is_available() or not token:
        return None
    from chhoo.finder import load_heron
    from chhoo.patram_reader import PatramReader, load_patram
    ask, details = load_patram(token)
    return PatramReader(ask, load_heron("cuda:0"), details)


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="PDF in, accessible page out")
    parser.add_argument("--results", type=Path, default=Path("results"), help="folder with saved readings")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--mock", action="store_true", help="MOCK answers for output/synthetic/synthetic.pdf")
    chosen = parser.parse_args()
    folder = Path("output/website-mock") if chosen.mock else chosen.results
    folder.mkdir(parents=True, exist_ok=True)
    reader = MockReader(Path("data/mock/answers.json")) if chosen.mock else live_reader()
    print("Patram is ready." if reader and not reader.is_mock else "MOCK answers." if reader
          else "No graphics card or no HF_TOKEN: only PDFs with saved readings will work.")
    app = make_app(Library(folder, reader, load_ocr()), Path("output/website-uploads"))
    print(f"Open http://127.0.0.1:{chosen.port}")
    app.run("127.0.0.1", chosen.port, threaded=True)


if __name__ == "__main__":  # pragma: no cover
    main()
