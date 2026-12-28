"""Read your own PDF with Patram on Kaggle. The notebook try_your_pdf.ipynb runs this file.

Settings: Accelerator GPU T4 x2, Internet on, secret HF_TOKEN (your own token, with access to bharatgenai/Patram1.5-7B).
Add your PDF with Add Input > Upload. About one minute for each page with a graph.
"""
import os
import shutil
import sys
from pathlib import Path

INPUTS, PUBLIC = Path("/kaggle/input"), Path("/kaggle/working/accessible_pages")


def main(inputs: Path = INPUTS, public: Path = PUBLIC) -> list[Path]:
    from chhoo.ocr import load_ocr
    from website import Library, live_reader
    pdfs = sorted(inputs.rglob("*.pdf"))
    if not pdfs:
        raise SystemExit("No PDF found. Use Add Input > Upload, then run again.")
    reader = live_reader()
    if reader is None:
        raise SystemExit("Turn on GPU T4 x2 and add the secret HF_TOKEN, then run again.")
    public.mkdir(parents=True, exist_ok=True)
    library, written = Library(public.parent / "readings", reader, load_ocr()), []
    (public.parent / "readings").mkdir(exist_ok=True)
    for pdf in pdfs:
        page = public / f"{pdf.stem}.html"
        page.write_text(library.make_page(pdf, pdf.stem.replace("_", " "), print), encoding="utf-8")
        written.append(page)
        print("Ready:", page.name)
    shutil.make_archive(str(public), "zip", public)
    print("Download accessible_pages.zip from the Output panel. Each file opens in a phone browser with TalkBack.")
    return written


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    if "HF_TOKEN" not in os.environ:
        raise SystemExit("Add the secret HF_TOKEN, then run again.")
    main()
