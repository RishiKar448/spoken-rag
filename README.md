# Spoken RAG

Ask questions across hours of lectures and podcasts. Every claim in an answer is cited to **who said
it** and **when**, and plays as a clip. Answer quality is measured on a human-verified eval set, not
judged by eye.

> Work in progress. See [docs/PLAN.md](docs/PLAN.md) for milestones. Results will appear here only
> once measured ([docs/RESULTS.md](docs/RESULTS.md)).

## Pipeline

```
lecture / podcast media
  -> 16 kHz mono audio (ffmpeg)
  -> faster-whisper large-v3-turbo: words with timestamps, Silero VAD
  -> pyannote community-1: speaker turns
  -> word-level speaker attribution
  -> sentence-aware, speaker-turn chunks that keep their timestamps
  -> (next) Postgres + pgvector hybrid search, reranking, cited answers with clips
```

## Quick start

```bash
uv sync
cp .env.example .env        # add HF_TOKEN (and later ANTHROPIC_API_KEY)
uv run pytest
uv run spokenrag corpus-archive MIT6.006F11 --match _lec --limit 3
uv run spokenrag ingest mit6006f11-01
```

## Data and license

The corpus is MIT OpenCourseWare lectures, obtained through the Internet Archive and licensed
[CC BY-NC-SA](https://creativecommons.org/licenses/by-nc-sa/4.0/). Attribution for each episode is in
`data/corpus.json`. Derived data and any models fine-tuned on it are shared under the same license,
for non-commercial use only. The code is MIT licensed.
