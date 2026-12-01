# Spoken RAG

Ask questions across hours of lectures and podcasts. Every claim in an answer is cited to **who said
it**, **when**, and **which slide was on screen**, and plays as a clip. Quality is measured on
human-verified data, not judged by eye.

> **Status: work in progress.** Ingestion of speech and lecture slides works end to end; retrieval and
> answering are next. See [docs/PLAN.md](docs/PLAN.md) for the roadmap and [docs/RESULTS.md](docs/RESULTS.md)
> for every measured number, with the command that produced it.

## What works today

**Speech:** media -> 16 kHz audio (ffmpeg) -> faster-whisper large-v3-turbo with word timestamps and
Silero VAD -> pyannote community-1 speaker turns -> word-level speaker attribution -> sentence-aware,
speaker-turn chunks that keep their timestamps.

**Lecture video (computer vision):** OpenCV samples frames at 1 fps -> blurred grayscale signatures ->
cut detection by mean absolute difference -> stable shots -> slide vs camera-shot classification ->
merge a slide shown again after a cut-away -> keyframes OCR'd with PP-OCR models on ONNX Runtime ->
each transcript chunk carries the text of the slides on screen while it was spoken.

| Measured so far (details in RESULTS.md) | |
|---|---|
| ASR speed, RTX 4050 laptop (6 GB) | 52-67x real time |
| Slide detection, MIT 6.0001 L1 vs the official deck | 30/34 slides recovered, 0 false detections in 44 keyframes |
| Frame sampling + slide classification | 326x real time on CPU |

## Roadmap
Hybrid search (BM25 + dense) over transcript and slide text, with Contextual Retrieval and a reranker;
cited answers with clips; speaker-scoped and cross-episode questions; abstention; a fine-tuned embedder
and reranker; a published eval (retrieval, faithfulness, timestamp hit rate, slide detection and OCR
accuracy, latency, cost); a web UI. Full list in [docs/PLAN.md](docs/PLAN.md).

## Quick start

```bash
uv sync
cp .env.example .env        # HF_TOKEN for diarization; ANTHROPIC_API_KEY later
uv run pytest
uv run spokenrag ingest mit60001f16-01 --no-diarize   # download, transcribe, chunk
uv run spokenrag slides mit60001f16-01                # detect + OCR slides, attach to chunks
```

`uv run spokenrag corpus-archive <archive.org item> --match <pattern>` adds more CC-licensed lectures.

## Data and license

The corpus is MIT OpenCourseWare lectures, obtained through the Internet Archive and licensed
[CC BY-NC-SA](https://creativecommons.org/licenses/by-nc-sa/4.0/). Attribution for each episode is in
`data/corpus.json`. Media and derived data are not in this repo. Derived data and any models fine-tuned
on it are shared under the same license, for non-commercial use only. The code is MIT licensed.
