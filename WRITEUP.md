# Chhoo Ke Dekho: graphs a blind student can read, with numbers we checked

Patram Innovision, Track 4 (Built for Bharat)

## The problem

Textbooks and government reports are full of bar and line graphs. A screen reader such as TalkBack skips them. An AI model can
describe a graph, but it can also say a wrong number with full confidence, and a blind student cannot look and notice it.

In our first hand-run test (26 Dec 2026, one damaged graph, far too small to be an accuracy result), Patram read 0 of 8 values
exactly on a tilted, blurred graph. It also gave a number for a bar whose top was covered with ink.

## What we built

A website. A PDF goes in, one accessible page comes out. Nobody marks the graphs by hand. Every graph gets a one-sentence summary,
key facts and a data table. The page is plain HTML with headings, table headers and no script, so it works with a keyboard and a
screen reader. We checked it by keyboard in a browser. A test with TalkBack on a phone: NOT MEASURED YET.

## How it works

1. Docling Heron, an open layout model, marks the pictures on a page.
2. **Patram 1.5 says bar, line or other, and reads the whole graph with one JSON question.** Patram does all the reading.
3. Plain code measures the bars and points in the pixels and turns them into values with the printed axis.
4. A number is shown only if Patram and the measurement agree within 2% of the axis range, after adding the possible measuring error.
5. If a graph has no axis, but prints its numbers at the bars, a second open tool (RapidOCR) must read the same number at the same bar, and
   the numbers must fit the heights of the bars. The page then says "printed on the graph, not measured", never "checked".
6. Everything else is hidden. The page says "Could not be checked. Ask a teacher." and gives the reason.

Patram agreeing with itself is never used as proof.

## Results

Without Patram, on graphs we drew, with wrong answers made on purpose (not used while building the checks):

| Check | Wrong numbers shown | Correct numbers shown |
| --- | --- | --- |
| Pixel measurement, bars | 0 of 4050 | 567 of 675 |
| Pixel measurement, line points | 0 of 1926 | 274 of 321 |
| Values covered by ink | 0 of 640 | 0, as planned |
| Numbers printed at the bars | 0 of 5976 | 199 of 758 |

With Patram's real answers:

| Question | Patram alone | Patram + our checks |
| --- | --- | --- |
| Wrong numbers shown, real graphs | NOT MEASURED YET | NOT MEASURED YET |
| Correct numbers shown, real graphs | NOT MEASURED YET | NOT MEASURED YET |
| Correct numbers hidden by mistake, real graphs | does not apply | NOT MEASURED YET |
| Graphs found on 30 test pages | NOT MEASURED YET | - |
| ChartQA, 50 bar and line questions | NOT MEASURED YET | - |
| 4-bit or full weights: accuracy, speed, memory | NOT MEASURED YET | - |
| Pages per minute, cost for 1,000 pages | NOT MEASURED YET | - |

## What does not work

- **Safe is not the same as useful.** On our 8 tuning graphs from two government reports, with correct pretend answers, only 3 of the 8 graphs showed any number: Figure 3.9 (up to 15 of 15), Figure 3.1 (up to 4 of 26) and Figure 3.2 (3 of 16).
- "Women and Men in India 2023", PDF page 40, is drawn about 0.7 lower than the report's own table, and a line crosses the bars. At best
  4 of 26 correct values were shown there. 3 of 890 answers that are wrong by the table were shown, because they match the drawing.
  We can only check the drawing.
- Sideways bars, names in two rows or turned on their side, two axes, and graphs that mix bars and lines are not supported.
- Titles and names come from Patram and are not checked. The page says so.
- User feedback: NOT MEASURED YET. No student has tried it.

## Open and reusable

Patram 1.5 (Apache 2.0) runs on our own GPU. All other parts are open source. The code, the test plan and the command that prints every
result (`python evaluate.py`) are in the repository. AI coding tools were used to write the code.
