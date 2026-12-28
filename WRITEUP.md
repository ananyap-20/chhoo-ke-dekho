# Chhoo Ke Dekho: graphs a blind student can read

Ananya Pandey (solo). Patram Innovision, Track 4: Built for Bharat.
Website: https://ananyap-20.github.io/chhoo-ke-dekho/ | Code: https://github.com/ananyap-20/chhoo-ke-dekho

## The problem

Reports and textbooks are full of bar and line graphs. A screen reader such as TalkBack skips them. An AI model can describe a graph, but it
can also say a wrong number and sound sure, and a blind student cannot look and notice it. So the student needs the numbers, and needs to know how far to trust each one.

## What we built

A PDF goes in, one accessible web page comes out. Nobody marks the graphs by hand. Every graph gets one sentence, key facts and a data table.
The page is plain HTML with headings and table headers and no script. It never hides a number silently.

1. Docling Heron, an open layout model, marks the pictures on a page. Our code straightens each one.
2. **Patram 1.5 says bar, line or other, then reads the whole graph with one JSON question.** Patram does all the reading. We run it ourselves on a Kaggle GPU.
3. Plain code measures bars and points in the pixels. A second open tool (RapidOCR) looks for the printed numbers.
4. Every number gets one of four levels:

| The page says | It means |
| --- | --- |
| about 47 | The pixel measurement agrees within 2% of the axis range |
| printed on the graph, not measured | The second tool read the same number at the same place |
| place not checked | The second tool read the same number, but its place could not be proved |
| Could not be checked. Ask a teacher. | Nothing supports the number, so it is hidden |

Patram agreeing with itself is never used as proof.

## Results

Target documents: 30 test pages from two MoSPI reports ("Women and Men in India 2023", "Youth in India 2022"), chosen before any model saw them: 20 with graphs, 10 without.

| Test | Patram alone | Our page |
| --- | --- | --- |
| Real graphs that print their numbers (15 graphs, 205 numbers): wrong numbers shown | 1 | **0** |
| The same: correct numbers shown | 204 | 162 (146 of them with "place not checked") |
| Graphs we drew, some damaged (19 graphs, 115 numbers): wrong numbers shown | 18 | **0** |
| The same: correct numbers shown | 90 | 86 |
| ChartQA, 50 bar and line questions (public benchmark) | 42 right (84%) | - |

- **Tilt is what breaks the reading.** On one graph, 2 degrees of tilt took Patram from 8 of 8 correct to 1 of 8. Straightened by our code: 8 of 8.
- **Let the model say "I don't know".** For a bar covered with ink (true value 46), a plain question gave 60 and 35. With an ending that allows "I don't know", Patram called it illegible both times.
- **4-bit works.** On 10 drawn graphs it had the same accuracy as full weights (50 of 56 correct, 0 wrong) with 7.7 GiB of GPU memory instead of 19.9 GiB.
- **Speed and cost** on two T4 cards: 1.19 pages a minute, about $9.82 for 1,000 pages at list price. One reading serves every student.

## What does not work, and what we do not know

- The true values of the real graphs were typed by an AI assistant before it saw Patram's answers for these graphs. No person has checked them yet.
- The two newest rules were added after we saw that the older rules hid almost every number on real graphs. So the "our page" result on real graphs is not fully blind.
- We still hide 42 correct numbers of 205. At the level "place not checked", two swapped numbers would not be noticed. That is why the page says it.
- 7 test graphs print no numbers. All their numbers stay hidden or could not be read, and they are not in the table. Stacked bars, sideways bars without numbers and graphs that mix bars and lines are not supported.
- 6 of 30 graphs gave no usable answer.
- **No blind student has used it yet, and we have not tested it with TalkBack on a phone.** That is the first next step. Scanned textbooks are the second.

## Open and reusable

Patram 1.5 (Apache 2.0) with open tools. `kaggle/final_run_cell.py` repeats the whole run on a free Kaggle GPU, `python evaluate.py` prints every result, and
`kaggle/try_your_pdf.ipynb` reads your own PDF. AI coding tools (Claude) wrote the code and helped with the tests, this text and the video.
