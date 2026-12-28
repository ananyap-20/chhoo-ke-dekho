# Hear The Graph

Blind students in India cannot use the graphs in their textbooks. This project reads
bar and line graphs from a textbook PDF once, checks the values, and publishes an
accessible web page that any student can open on a phone.

Built for Patram Innovision by BharatGen, Track 4 (Built for Bharat).

**Website with real readings: https://ananyap-20.github.io/chhoo-ke-dekho/**

## Results (28 Dec 2026)

Everything here comes from `python evaluate.py`. The full output, with the bad results, is in `data/measured/results_2026-12-28.txt`.

**Real graphs.** 15 test graphs from two government reports print their numbers, so every number can be compared exactly: 205 numbers.

| | Correct | Wrong |
| --- | --- | --- |
| Patram 1.5 alone | 204 | 1 |
| Our page, number and place checked | 16 | 0 |
| Our page, shown with the warning "place not checked" | 146 | 0 |
| Our page, hidden | 42 | 1 |

The true values (`data/printed_truth.json`) were typed by an AI assistant (Claude) from the pictures and committed before it saw Patram's answers for these
graphs. **No person has checked them yet.** The other 7 test graphs that were found print no numbers, so they are not in this table.

**Graphs we drew**, 19 graphs with 115 numbers, some tilted, blurred or partly covered: Patram alone gave 18 wrong numbers. With our checks
**0 wrong** were shown, and 86 of 115 correct ones.

**One damaged graph with 8 values, Patram alone:**

| Picture | Correct | Wrong |
| --- | --- | --- |
| Clean | 8 | 0 |
| Blurred | 8 | 0 |
| Tilted by 2 degrees | 1 | 7 |
| Tilted, then straightened by our code | 8 | 0 |
| Tilted, blurred and one bar covered | 1 | 6 |
| The same, straightened | 7 | 1 |

So every graph is straightened first. The covered bar is really 46. Asked plainly, Patram said 60 and 35. Asked with the ending *If this cannot be
read from the page as asked, say "I don't know"*, it called the bar illegible both times.

**ChartQA** (public): 42 of 50 bar and line questions right, 84% (5% rule). Patram may have seen ChartQA in training.

**4-bit or full weights**, 10 drawn graphs: both 50 of 56 correct and 0 wrong. 4-bit needs 7.7 GiB of GPU memory, full weights 19.9 GiB. 4-bit was a little slower
(30.2 s against 27.5 s for each graph).

**Speed and cost** on two T4 cards: 1.19 pages for each minute, 31.6 s for a graph (middle), about $9.82 for 1,000 pages at list price.

**Finding graphs:** on 19 of the 20 test pages with graphs at least one graph was found, and on none of the 10 pages without. Nobody has judged the boxes one by one.
Of 30 graphs that were read, 6 gave no usable answer: 5 did not have one value for each place, or were broken, and 1 mixes bars and a line.

**Not measured:** a blind student using it, TalkBack on a real phone, scanned textbooks.

## Try your own PDF

`kaggle/try_your_pdf.ipynb` reads your PDF with Patram on a free Kaggle GPU and gives one accessible page for each PDF.

1. In Kaggle choose Create > New Notebook, then File > Import Notebook, and give it `kaggle/try_your_pdf.ipynb`.
2. Turn on GPU T4 x2 and Internet. Add your own Hugging Face token as the secret `HF_TOKEN` (it needs access to `bharatgenai/Patram1.5-7B`).
3. Add your PDF with Add Input > Upload, run the cell, and download `accessible_pages.zip`. Each graph takes about one minute.

We ran it with the real model on 2 pages. It has not been tried on a scanned book.

## Run it (Windows PowerShell, Python 3.11 or newer)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest
.venv\Scripts\python run_mock.py
.venv\Scripts\python website.py --mock
```

Open http://127.0.0.1:8000 and choose `output\synthetic\synthetic.pdf`. These are MOCK answers for graphs we drew.

## The website

`website.py` takes a PDF and gives one accessible page: a summary, key facts and a table for every graph. No marking by hand.

- With a graphics card, and the token in the environment variable `HF_TOKEN`, Patram reads the PDF there and then. The model needs about 16 GB
  of GPU memory. This path has not been run yet.
- Without one, it shows PDFs that were read before: put the files from `chhoo_results.zip` in `results/` and choose the same PDF. Our
  Kaggle run reads only the 38 pages in `data/graph_test_pages.json`, and the page says which pages were read.
- For any other PDF it says that nobody has read it yet. It never guesses.

The website answers only on your own computer (127.0.0.1). The uploaded PDF is deleted after reading. The page is one HTML file: to try it with
TalkBack, save it in the browser and send the file to the phone.

## Get the results again

1. **Kaggle.** Paste `kaggle/final_run_cell.py` into one cell (GPU T4 x2, internet on, secret `HF_TOKEN`) and run it, about 65 minutes. It does the damage
   tests, graph finding, reading, the benchmark, 4-bit against full weights and the times. If it stops, run it again: saved work is skipped.
   Then download `chhoo_results.zip` and unzip it into `results/`.
   The cell is made from the files in `chhoo/` by `python build_final_cell.py`.
2. **Results.** `python evaluate.py` prints everything. `--recheck` also tests the checks again on synthetic graphs.
3. **Website.** `python build_site.py` writes `public/`.
4. **A person's own true values (not done yet).** `python graph_test.py` builds a page to count graphs and type values. Put `graph_labels.json` in `results/`.

## How it works

1. `chhoo/pipeline.py` opens the PDF and saves every raw answer to `readings.jsonl`.
2. `chhoo/readers.py` has one `Reader` interface. `MockReader` returns saved sample answers.
   `PatramReader` in `chhoo/patram_reader.py` runs Patram 1.5 on our own GPU.
   `chhoo/finder.py` finds the graphs: the open layout model Docling Heron marks pictures on the
   page, and Patram says bar, line or other. Marking by hand is only a backup.
3. `chhoo/parsing.py` turns raw answers into numbers. Doubtful answers never become numbers.
4. `chhoo/checking.py` measures the pixels and compares them with Patram. It uses `axis.py`, `colours.py`,
   `bars.py`, `lines.py` and `ocr.py`. `printed.py` matches numbers that are printed at the bars.
5. `chhoo/schema.py` is the JSON format for one graph.
6. `chhoo/summary.py` writes the summary and key facts with plain code, not an AI model.
7. `chhoo/site.py` writes the accessible page and `website.py` serves it.
8. `build_site.py` makes the public website from saved readings. It refuses MOCK answers.
9. `chhoo/gpu_run.py` is the Kaggle run, `chhoo/benchmark.py` picks the public questions, and `chhoo/results.py` counts.

`chhoo/straighten.py` measures the tilt of a graph and removes it, for Patram and for the checks.
Every area found on a page, also the ones Patram rejects, is saved in `readings.areas.jsonl`.
`chhoo/synthetic.py` draws 19 test graphs with invented values.
`data/mock/answers.json` holds the MOCK answers, with deliberate mistakes listed at the top.

## Checking rules

- One JSON question per graph. A direct question only for doubtful values.
- Patram agreeing with itself is never proof. Pixel measurement is the main check.
- A bar top must be one straight edge across the full bar width. If not: not reliable.
- Patram does all the reading. A separate open-source OCR tool is used only to check axis
  numbers or printed labels. It never supplies a value. If it disagrees with Patram, the axis
  is rejected.
- The OCR tool is RapidOCR (Apache 2.0). It also finds the printed category and legend names.
- A number is shown only if the measurement and Patram agree within 2% of the axis range, even after
  adding the possible measuring error. On a 0 to 90 axis 2% is 1.8, so an error of 1 can pass. The page
  therefore says "about".
- Everything on a graph is hidden if its names or colours are not clear.
- **Printed numbers.** Only where nothing could be measured, a number printed at the bar or point can be shown. Patram and the OCR tool must read
  exactly the same number, it must stand at exactly one bar, and the numbers must fit the heights of the bars. It is hidden if another number or
  bar of the graph is almost as high, because two such labels could be swapped and nobody could see it. The page
  says "printed on the graph, not measured" and never "checked".

- **Place not checked.** If the place cannot be proved, but the OCR tool read the same number somewhere on the graph, the number is shown with the warning
  "place not checked". Axis numbers do not count, and at least a quarter of all values must be found this way. In a test we changed one digit in the real answers 1,242 times: 1 wrong number was shown with
  this warning, the others were hidden. Two printed numbers that are swapped would **not** be noticed at this level.

This last level and the place-and-colour rule (`chhoo/placed.py`) were added on 28 Dec, after we saw that the older rules hid almost every number on
real graphs. So the real-graph result for our page is not fully blind. The result for Patram alone is.

## Test of the checks, without Patram

We drew the graphs and made up the answers, many of them wrong on purpose. `python evaluate.py` prints this from
`data/measured/checks.json`. The graphs were not used to build the checks.

| | Wrong answers shown | Correct answers shown |
| --- | --- | --- |
| Pixel measurement, bars | 0 of 4050 | 567 of 675 |
| Pixel measurement, line points | 0 of 1926 | 274 of 321 |
| Values covered by ink | 0 of 640 | 0 of 80, as planned |
| Printed numbers, graphs without an axis | 0 of 5976 | 199 of 758 |

"Wrong" means more than 2% of the axis range away. For printed numbers every other number counts as wrong. While building the printed rule two
kinds of wrong numbers got through: labels swapped between two bars of almost equal height, and a last digit that the OCR tool lost. Both were
fixed by hiding more, and then tested on new graphs.

`tests/test_attacks.py` and `tests/test_printed.py` hold graphs built to push a wrong number through.

**Real graphs, with correct pretend answers (still no Patram).** On the 8 tuning graphs, only 3 of the 8 graphs showed any number: Figure 3.9 (up to 15 of 15), Figure 3.1 (up to 4 of 26) and Figure 3.2 (3 of 16). The result can change with the crop, so five
crops were tried:

| Graph | Correct values shown (worst to best crop) | Wrong ones shown |
| --- | --- | --- |
| wm2023-p040, Figure 3.1 | 0 to 4 of 26 | 3 of 890 |
| wm2023-p043, Figure 3.3 | 0 to 0 of 9 | 0 of 310 |
| wm2023-p135, Figure 6.1 | 0 to 0 of 17 | 0 of 575 |
| youth2022-p045, Figure 3.2 | 3 to 3 of 16 | 0 of 550 |
| youth2022-p051, Figure 3.5 | 0 to 0 of 1 | 0 of 30 |
| youth2022-p059, Figure 3.8 | 0 to 0 of 15 | 0 of 525 |
| youth2022-p059, Figure 3.9 | 0 to 15 of 15 | 0 of 525 |
| youth2022-p080, Figure 3.24 | 0 to 0 of 18 | 0 of 630 |

On page 40 the graph is drawn about 0.7 lower than the report's own table, and a line crosses the bars. The wrong answers shown there match the drawing.

The pretend-answer table for real graphs was measured on 27 Dec, before the two newest rules.

## Testing automatic graph finding

The test pages come from two government reports, not from a textbook: "Women and Men in India 2023"
and "Youth in India 2022", National Statistical Office, MoSPI, Government of India. The reports allow
reproduction with acknowledgement of the source. Links, page numbers and how the pages were chosen are
in `data/graph_test_pages.json`: 20 pages with bar or line graphs, 10 without, and 8 separate pages
used only to choose settings.

The result is at the top, under "Results".

## What the page does with doubtful values

- The table cell says "Could not be checked. Ask a teacher." and the page gives the reason.
- The summary says how many values could not be checked.
- The highest, the lowest and the trend of a series are left out if any of its values is missing.
- Two values that differ by less than twice the tolerance are called "too close to say".

## Public benchmark

50 questions about bar and line charts from ChartQA (Masry and others, 2022), 25 written by people and 25 made by a program, with a fixed seed.
The dataset page says GPL-3.0. The questions are read at run time, and only right or wrong is saved. Nothing from ChartQA is stored here.
Patram may have seen ChartQA in training.

## Known limits

- Straightening works up to 10 degrees. A page lying on its side is not noticed.
- If a graph has only one axis line, straightening can pick a wrong angle from the data lines.
- Automatic search can miss graphs. Graphs that mix bars and lines are not supported.
- Titles and category names come from the model and are shown as written, without a check.
- Graphs without a printed value axis cannot be measured. Their printed numbers are shown by the rules above.
- Graphs with an axis but no clear bars, such as 3D, stacked or sideways bars without printed numbers, stay hidden.
- If Patram and the OCR tool make the same small mistake on a printed number, and it still fits the height, it is shown.
- Sideways bars, category names in two rows or turned on their side, and two value axes are not supported. A second axis with only two
  printed numbers is not noticed.
- A cover that looks exactly like the bar or exactly like the background cannot be seen in the pixels.
- A graph can itself be drawn slightly wrong. In "Women and Men in India 2023", PDF page 40, the bars are drawn
  about 0.7 lower than the numbers in the report's own Table 2.5. We can only check the drawing.
- Real scans, patterned bars and bent pages: not measured.

## Value status

| Status | Meaning |
| --- | --- |
| `not_checked` | Read, but the checks have not run. The page does not show the number |
| `accepted` | The measurement and Patram agree. Shown as "about" |
| `printed` | Printed at the bar, read the same by Patram and the OCR tool. Shown as "printed on the graph, not measured" |
| `found` | The OCR tool read the same number somewhere on the graph. Shown with "place not checked" |
| `not_reliable` | Doubtful. The number is removed and a reason is given |

## Rules we follow

- Only Patram 1.5 reads graphs, and we run it ourselves. Docling Heron (Apache 2.0) only marks where
  pictures are. It never reads them.
- No source PDFs, page images or crops are stored here. Only links, page numbers and values.
- AI coding tools were used to write this code.
