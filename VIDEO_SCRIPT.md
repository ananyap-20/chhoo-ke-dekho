# Video script (about 2 minutes 30 seconds)

One real user task: **a blind student answers a homework question from a government report, alone, on an Android phone
with TalkBack.** Question: "In which census year did literacy in the age group 15-19 first go above 75%?"
(Youth in India 2022, PDF page 59, Figure 3.9.)

Before you record: finish the Kaggle run and put the results in `results/`. Check that this graph is on the page you get.
If it is not, or if its numbers are hidden, use another graph and another question. Do not act out a result that you did not get.
Ask the student for permission to record. Show only what really happens. If the student cannot answer, keep that in the video.

| Time | Picture | Voice |
| --- | --- | --- |
| 0:00-0:20 | The PDF page on the phone. TalkBack reads it and skips the graph. | "This is a government report. For a student who uses a screen reader, this graph is silent. The answer to the homework is inside it." |
| 0:20-0:45 | `website.py` in the browser. Choose the PDF, press "Read the graphs". The status line changes. | "A teacher gives us the PDF. Nobody marks the graphs by hand. Patram 1.5, an Indian open model, finds and reads every bar and line graph." |
| 0:45-1:35 | The phone. TalkBack on, screen and sound recorded. The student jumps by headings to Figure 3.9, hears the summary, and moves down the table. | No voice-over. Let TalkBack and the student speak. The student says the answer. |
| 1:35-2:00 | A graph where a number is hidden: "Could not be checked. Ask a teacher." | "Patram can be wrong, and a blind student cannot see that. So we measure the bars in the picture. If the measurement does not agree, we hide the number, and we say so." |
| 2:00-2:20 | The table from `evaluate.py`: Patram alone, Patram with our checks. | "On real graphs, Patram alone showed NOT MEASURED YET wrong numbers. With our checks: NOT MEASURED YET. The checks also hid NOT MEASURED YET correct numbers." |
| 2:20-2:30 | The page on the phone. | "Chhoo Ke Dekho. One PDF in, one page every student can read." |

Fill the three "NOT MEASURED YET" parts from `python evaluate.py`. If a number is still missing, cut that sentence.
