# Progress

Newest session first. Each entry covers what was done, what was measured, what's next and any blockers.

## 2026-11-28: housekeeping
- Rishi decided to keep the project **local only** for now: no GitHub remote. Local git commits are the
  history. Don't use any company repo; this is personal work.
- Set this repo's git identity to `Rishi Kar <rishikar2222@gmail.com>` (repo-local config). The global
  identity is a work account.
- First local commit made, containing the session 1 state below.
- HF_TOKEN: Rishi agreed to set it up; once it's in `.env`, diarization can be tested (next step 1 below).
- ANTHROPIC_API_KEY: explained why it's needed from M2 (cited answers, Contextual Retrieval, synthetic
  questions, LLM judge). Rishi hasn't decided yet. Fallback: Groq free tier for bulk jobs, with
  citations matched in our own code.

## 2026-11-25: session 1 (M1 ingestion working)

**State:** M1 is partly done. Ingestion runs end to end on real MIT OCW lectures without diarization.
Nothing has been committed yet: the repo has no commits (Rishi to approve the first commit).

**Done**
- Project skeleton, uv environment (Python 3.12, torch 2.8 cu128, faster-whisper 1.2.1, pyannote 4.1,
  sentence-transformers 6.3), context docs, MIT LICENSE.
- Pipeline in `src/spokenrag/`: corpus from archive.org, download, 16 kHz wav, batched faster-whisper
  with word timestamps, pyannote diarization (written, **not yet run**), word speaker assignment,
  sentence-aware chunking. 12 unit tests pass and ruff is clean.
- Corpus has 3 lectures of MIT 6.006 Fall 2011. Lectures 01 and 02 are ingested (transcripts + chunks
  in `data/`, gitignored).

**Measured:** ASR at 52x real time on a 48.9-minute lecture (RESULTS.md).

**Observed, not yet measured:** ASR errors on names and terms ("Srini Davidas" for Devadas, "lecture
engineering" for electrical engineering, "ocw .mit .edu"). The M1 WER benchmark should quantify these.
Try `initial_prompt` or hotwords with course vocabulary as a cheap fix, measured before and after.

**Blockers (need Rishi)**
1. `.env` doesn't exist yet. Copy `.env.example` and add a personal **HF_TOKEN** after accepting the terms
   at https://huggingface.co/pyannote/speaker-diarization-community-1. Then run
   `uv run spokenrag ingest mit6006f11-03` without `--no-diarize` to test diarization. Delete
   `data/transcripts/mit6006f11-0{1,2}.json` to redo those with speakers.
2. **ANTHROPIC_API_KEY** (personal, not an employer's) is needed from M2.
3. Docker Desktop isn't running; start it before `docker compose up -d` (M2).

**Next steps, in order**
1. Run diarization once HF_TOKEN is set; check VRAM on 6 GB and how speakers land in chunks.
2. Corpus metadata: archive.org titles are just the identifier ("MIT6.006F11, lecture 1"). Pull real
   lecture titles from the OCW course page or captions.
3. WER benchmark: get OCW's human transcripts for 2-3 lectures, normalize text (jiwer), and report
   WER for large-v3-turbo. Add Parakeet-TDT-0.6B-v3 as the comparison (NeMo on Windows may need WSL;
   check first).
4. Find multi-speaker, openly licensed sources (OCW seminars or panels, CC podcasts) for the
   speaker-attribution demo.
5. Then M2: pgvector store, baseline retrieval, episode-split eval set.
