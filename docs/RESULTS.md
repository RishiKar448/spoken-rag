# Results

Only measured numbers go here. Each entry records the date, git commit, data split, exact command and
hardware, so anyone can rerun it. Numbers in README or on the resume must come from this file.

## Ingestion throughput

| Date | Commit | Episode(s) | Audio | Stage | Speed (x real time) | Hardware |
|---|---|---|---|---|---|---|
| 2026-11-25 | 4b2964d | mit6006f11-02 | 48.9 min | ASR, faster-whisper large-v3-turbo, int8_float16, batch 8, word timestamps (model already cached; load 8.2 s, not counted) | 52.0x | RTX 4050 Laptop 6 GB |
| 2026-12-01 | fc409e7 | mit60001f16-01 | 43.1 min | same ASR settings (model load 15.3 s, not counted) | 66.6x | RTX 4050 Laptop 6 GB |
| 2026-12-01 | fc409e7 | mit60001f16-01 | 43.1 min video, 480x360 | slide detection: OpenCV frame sampling at 1 fps (2,584 frames) + signatures + slide classifier | 326x (7.9 s) | Intel i7-12650HX CPU (20 threads) |
| 2026-12-01 | fc409e7 | mit60001f16-01 | 44 keyframes | OCR, RapidOCR (PP-OCR ONNX models) on CPU, 2x upscale | 109.4 s total, about 2.5 s/slide | Intel i7-12650HX CPU |

Commands: `uv run spokenrag ingest mit6006f11-02 --no-diarize`, `uv run spokenrag ingest mit60001f16-01 --no-diarize`,
`uv run spokenrag slides mit60001f16-01`. On the first ASR run (mit6006f11-01) the model download happened inside the
timer, so that run's 8x is not a valid measurement and was replaced.

## Slide detection

**Lecture:** MIT 6.0001 F16 lecture 1 (n = 1 lecture so far; tuned and measured on the same lecture,
so these are **development** numbers, not held-out ones).
**Ground truth:** the official slide deck PDF from OCW (`MIT6_0001F16_Lec1.pdf`): 34 content slides
(page 35 is the OCW license page).
**Check:** every one of the 44 keyframes was inspected by eye on a contact sheet and matched to a deck page.

| Measure | Value |
|---|---|
| Keyframes detected | 44 |
| False detections (camera shots of the lecturer or room counted as slides) | 0 / 44 |
| Live-coding screen captures (real on-screen content, not deck slides) | 7 |
| Slide keyframes | 37, covering 30 distinct deck slides (7 extra are animation builds of the same slide) |
| **Deck slides recovered** | **30 / 34 (88%)** |
| Missed | p3 Course info, p4 Course policies, p5 Recitations, p30 Simple operations (not yet checked whether they were on screen at all) |
| Chunks with slide text attached | 40 / 41 |

OCR quality is not measured yet. By eye, words are right but spaces are often missing at 1x
("whatiscomputation"); 2x upscaling restores most of them. A CER eval against the deck
PDF's text layer is planned.

## Search (2026-12-19)

**Data:** 12 lectures of MIT 6.0001 F16, 553 passages, 411 slides.
**Questions:** 44 answerable (22 dev from odd-numbered lectures, 22 test from even-numbered ones), in
`eval/questions.json`. They were written from the course topics before looking at the transcripts (commit 1ea144c).
**Answer key:** time spans. For each question the top 3 results of keyword and meaning search, with and without slide
text, were pooled and judged, plus some neighbouring passages. Correct moments that no method returned may be
missing. The questions and key were written with an AI assistant (Claude) and not checked by a second person.
**Command:** `uv run spokenrag eval` (code at commit 9038ebd). The 95% intervals are bootstrapped over questions.

| Test split (n = 22) | Slide text | hit@1 | hit@3 | hit@5 (95% CI) | MRR@10 |
|---|---|---|---|---|---|
| BM25 (keywords) | no | 0.36 | 0.73 | 0.86 (0.73-1.00) | 0.55 |
| Dense (bge-small) | no | 0.73 | 0.91 | 0.95 (0.86-1.00) | 0.81 |
| Hybrid | no | 0.59 | 0.91 | 0.91 (0.77-1.00) | 0.75 |
| BM25 (keywords) | yes | 0.64 | 0.82 | 0.82 (0.64-0.95) | 0.73 |
| Dense (bge-small) | yes | 0.64 | 0.91 | 0.95 (0.86-1.00) | 0.78 |
| **Hybrid (used)** | yes | 0.68 | 0.91 | **0.95 (0.86-1.00)** | 0.80 |

| Dev split (n = 22) | Slide text | hit@1 | hit@5 | MRR@10 |
|---|---|---|---|---|
| BM25 | yes | 0.73 | 0.91 | 0.80 |
| Dense | yes | 0.82 | 1.00 | 0.89 |
| **Hybrid (used)** | yes | 0.86 | 1.00 | 0.90 |

**What this shows.** Meaning search beats keywords alone. Hybrid and dense are too close to separate with 22 questions;
hybrid was kept because it led on dev. Slide text helped keyword search rank the right passage first (0.36 to 0.64 on
test) but made no clear difference to hybrid. The one hybrid miss on test is "Why does every recursive function need a
base case?": base cases come up throughout lecture 6, and the passages that explain why rank lower.

## Answers (2026-12-19)

Top 5 hybrid passages, Qwen3-1.7B in half precision on an RTX 4050 Laptop (6 GB), greedy decoding.
**Command:** `uv run spokenrag eval --answers` (commit 9038ebd). Every answer is in `results/eval.json`.

| | Dev | Test |
|---|---|---|
| Answerable questions that got an answer | 21 / 22 | 21 / 22 |
| ...with a citation within 15 s of a moment in the answer key | 18 / 22 | 14 / 22 |
| Off-topic questions refused | 5 / 5 | 4 / 5 |
| Written sentences kept / removed | 25 / 8 | 31 / 3 |
| Time per question, median / 95th percentile | 3.2 s / 5.1 s | 4.1 s / 6.4 s |

**First version, replaced.** The LLM was asked to write its own [n] citations, and a word-overlap rule removed
unsupported sentences. On test it answered 12 / 22, cited a marked moment in 10 / 22 and refused 3 / 5. The model often
put one citation after several sentences, or cited the wrong number, so correct answers were thrown away. Now code picks
the citation by embedding similarity. Its two thresholds were set on dev, but the first version's test answers had
already been read by then, so the test column is not fully untouched.

**Known failures**
- "What is a pointer in C?" was answered. The lectures mention pointers inside lists, so it looks on topic.
- Similarity is not proof. "Dictionaries also support storing multiple values under the same key, which is not possible
  with lists" passed the check and is misleading. Another answer added a garbage-collector detail the cited lecture moment does not mention.
- Of the 7 test answers without a marked citation, 1 has no answer at all. Some of the other 6 cite a moment that is on
  topic but doesn't explain the point; others cite a reasonable moment missing from the key. They are counted as misses.

## Not measured yet
Speech-to-text word error rate, slide OCR accuracy, and speaker attribution.
