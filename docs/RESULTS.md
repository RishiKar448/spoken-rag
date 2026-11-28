# Results

Only measured numbers go here. Each entry records the date, git commit, data split, exact command and
hardware, so anyone can rerun it. Numbers in README or on the resume must come from this file.

## Ingestion throughput

| Date | Commit | Episode(s) | Audio | Stage | Speed (x real time) | Hardware |
|---|---|---|---|---|---|---|
| 2026-11-25 | uncommitted | mit6006f11-02 | 48.9 min | ASR, faster-whisper large-v3-turbo, int8_float16, batch 8, word timestamps (model already cached; load 8.2 s, not counted) | 52.0x | RTX 4050 Laptop 6 GB |

Command: `uv run spokenrag ingest mit6006f11-02 --no-diarize`. On the first run (mit6006f11-01) the
model download happened inside the timer, so that run's 8x is not a valid measurement and was replaced
by this one.

## ASR accuracy (M1)
None measured yet.

## Retrieval and answer quality (M2+)
None measured yet.
