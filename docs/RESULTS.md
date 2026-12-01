# Results

Only measured numbers go here. Each entry records the date, git commit, data split, exact command and
hardware, so anyone can rerun it. Numbers in README or on the resume must come from this file.

## Ingestion throughput

| Date | Commit | Episode(s) | Audio | Stage | Speed (x real time) | Hardware |
|---|---|---|---|---|---|---|
| 2026-11-25 | cefbd2c | mit6006f11-02 | 48.9 min | ASR, faster-whisper large-v3-turbo, int8_float16, batch 8, word timestamps (model already cached; load 8.2 s, not counted) | 52.0x | RTX 4050 Laptop 6 GB |
| 2026-12-01 | see git log, "slides" commit | mit60001f16-01 | 43.1 min | same ASR settings (model load 15.3 s, not counted) | 66.6x | RTX 4050 Laptop 6 GB |
| 2026-12-01 | see git log, "slides" commit | mit60001f16-01 | 43.1 min video, 480x360 | slide detection: OpenCV frame sampling at 1 fps (2,584 frames) + signatures + slide classifier | 326x (7.9 s) | i7 CPU, 20 threads |
| 2026-12-01 | see git log, "slides" commit | mit60001f16-01 | 44 keyframes | OCR, RapidOCR (PP-OCR ONNX models) on CPU, 2x upscale | 109.4 s total, about 2.5 s/slide | i7 CPU |

Commands: `uv run spokenrag ingest mit6006f11-02 --no-diarize`, `uv run spokenrag ingest mit60001f16-01 --no-diarize`,
`uv run spokenrag slides mit60001f16-01`. On the first ASR run (mit6006f11-01) the model download happened inside the
timer, so that run's 8x is not a valid measurement and was replaced.

## Slide detection (M1b)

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
("whatiscomputation"); 2x upscaling restores most of them (see DECISIONS). A CER eval against the deck
PDF's text layer is planned (PLAN M1b).

## ASR accuracy (M1)
None measured yet. OCW publishes a human transcript PDF for each 6.0001 lecture (16 pages for lecture 1),
which can be the WER reference.

## Retrieval and answer quality (M2+)
None measured yet.
