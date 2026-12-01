# CLAUDE.md

Spoken RAG is question answering over lectures and podcasts. Each claim in an answer is cited to the
speaker who said it and to the exact timestamp, and it plays as a clip. It is Rishi's portfolio project
for SDE-1 and junior ML roles at ML startups, so **measured, honest evaluation is the point of the
project**, not an add-on.

**Start every session by reading `docs/PROGRESS.md`** (current state and next steps). Then read
`docs/PLAN.md` (milestones) and `docs/DECISIONS.md` (why things are the way they are). At the end of
a session, update PROGRESS.md: what was done, what was measured, what's next and any blockers.

## Why this project exists (positioning)

Single-episode Q&A with timestamps already ships free in YouTube's "Ask" and Spotify, and "chat
with YouTube" repos are common. This project competes on what those don't publish
(`docs/research_report_2026-11.md` has the evidence):
1. **Published accuracy**: retrieval Recall@k/nDCG, faithfulness, and a timestamp-citation hit rate
   on a human-verified, episode-split eval set.
2. **Speaker-attributed citations** across episodes ("what did X say about Y"), using Rishi's
   diarization and alignment experience from dubbing work.
3. **A fine-tuned retriever and reranker** with held-out gains (credible range: +5-10 points for the
   embedder, +10-20 nDCG@10 for the reranker; above +25 suggests leakage).
4. Later, **slide plus speech** retrieval for lecture video.

## Hard rules

- **Never write a metric into README, docs or a resume line unless it was measured in this repo.**
  Record how it was measured in `docs/RESULTS.md`, with the commit, data split and command.
- **Data must be openly licensed with attribution.** MIT OCW is CC BY-NC-SA, so the demo and any
  model fine-tuned on it must stay non-commercial and be released under CC BY-NC-SA. No YouTube
  scraping. **Never use employer data, client media, scripts or API keys**, which are confidential
  company property. Rishi must use his own keys in `.env`.
- **GPU is an RTX 4050 Laptop with 6 GB.** Load one model at a time and free it (see `asr.py`). Use
  free Colab/Kaggle T4s for fine-tuning.
- **Rishi has to be able to explain every part of this in an interview.** Prefer plain Python over
  frameworks (no LangChain or LlamaIndex). Keep code small and readable. Log every non-obvious
  choice in DECISIONS.md with the alternative considered.
- **The repo is public on GitHub under Rishi's personal account** (he asked to publish it on
  2026-12-01; it was local-only before). Commit after each working, tested step, with a real message,
  so the history shows the actual progression. Ask before pushing. **Never** put this project in a
  company repo, and never commit employer names, data or keys: it is public. This repo's git identity
  is set locally to his personal email; the global identity is a work account, which must not author
  commits here.
- Logs to keep current: `docs/PROGRESS.md` (session log, updated every session), `docs/DECISIONS.md`
  (each non-obvious choice), `docs/RESULTS.md` (measured numbers only), and the git history.
- Keep scope tight. GraphRAG, ColBERT and VLM captioning stay stretch goals until an ablation shows
  they help.

## Commands

```bash
uv sync                                    # create .venv with locked deps (torch cu128)
uv run pytest                              # unit tests, no GPU needed
uv run spokenrag corpus-archive MIT6.006F11 --match _lec --limit 3   # add OCW lectures to data/corpus.json
uv run spokenrag ingest <episode_id>       # download -> 16 kHz wav -> ASR -> diarize -> chunk
uv run spokenrag ingest --all --no-diarize # skip diarization (e.g. no HF_TOKEN yet)
docker compose up -d                       # Postgres 17 + pgvector on localhost:5433 (milestone 2+)
```

Windows: run commands in Git Bash or PowerShell from the project root. The system-wide Python has a
broken faster-whisper (no ctranslate2), so always use `uv run`, never bare `python`. The shell usually
has the Anaconda env `s2st` active (`VIRTUAL_ENV` set). uv then warns and correctly ignores it, and
`unset VIRTUAL_ENV` silences the warning. pyannote's "torchcodec is not installed correctly" warning is
expected on Windows and harmless, because `diarize.py` passes audio in memory.

## Layout

```
src/spokenrag/
  schema.py     Word, Turn, Transcript, Chunk, Episode (pydantic). All times in seconds.
  config.py     paths under data/, model names, env vars
  corpus.py     archive.org item -> corpus.json entries (CC license required)
  audio.py      download, ffmpeg (bundled via imageio-ffmpeg) -> 16 kHz mono wav
  asr.py        faster-whisper large-v3-turbo, batched, word timestamps, Silero VAD
  diarize.py    pyannote community-1 (gated on HF), exclusive turns
  align.py      word -> speaker by max overlap
  chunking.py   sentence-aware, speaker-turn chunks that keep timestamps
  ingest.py     the idempotent pipeline; each stage is skipped if its output exists
  cli.py        `spokenrag` command
tests/          pure-logic tests (no GPU, no network)
data/corpus.json  tracked; data/{media,audio,transcripts,chunks} are gitignored
docs/           PLAN, PROGRESS, DECISIONS, RESULTS, research report
```
