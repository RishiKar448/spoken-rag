# Decisions

One entry per non-obvious choice: what was chosen, the alternative, and why. This doubles as
interview prep. Newest at the bottom.

## 2026-11-17: faster-whisper batched pipeline instead of WhisperX
**Chose:** faster-whisper 1.2.x `BatchedInferencePipeline`, large-v3-turbo, int8_float16, word timestamps.
**Alternative:** WhisperX 3.8 (wav2vec2 forced alignment for sharper word times).
**Why:** faster-whisper gives word timestamps and Silero VAD natively, with fewer dependencies (WhisperX
needs a 3.8.7 pre-release on Windows for a CUDA-detection fix). Citation tolerance is several seconds, so
cross-attention word timing is probably precise enough. **Revisit** if the timestamp hit rate in M2
shows boundary errors; WhisperX alignment is the first thing to try.

## 2026-11-17: pyannote community-1, with exclusive turns and in-memory audio
**Chose:** `pyannote/speaker-diarization-community-1` (pyannote.audio 4.x). Use the
`exclusive_speaker_diarization` output and pass the waveform as a tensor.
**Alternative:** NVIDIA Sortformer (capped at 4 speakers), pyannoteAI Precision-3 (paid, about €0.11/h),
pyannote 3.1 (older, higher DER).
**Why:** best open DER in the pyannote README table (AMI 17.0 vs 18.8 for 3.1). Exclusive turns don't
overlap, so each word maps to exactly one speaker. Passing a tensor avoids torchcodec, which needs FFmpeg
DLLs on Windows. Precision-3 stays available as an accuracy reference for the DER benchmark.

## 2026-11-17: speaker attribution by maximum overlap
Each word takes the turn that overlaps it most; a word in a gap takes the nearest turn within 1 s,
otherwise none. This is simple and testable. Known weakness: back-channel words ("yeah") inside another
speaker's turn are mislabeled. Measure it before fixing.

## 2026-11-17: chunking by whole sentences, with speaker turns as soft boundaries
Chunks are about 180 words max (around 240 tokens) with one sentence of overlap, and never split a
sentence. A pause of 1.5 s or more counts as a sentence end, because ASR drops punctuation in fast
speech. A speaker change starts a new chunk only once the chunk has 60 or more words, so short
exchanges stay together. Speaker tags (`[SPEAKER_00]`) sit inline in chunk text so the generator can
attribute claims. **This is the M2 baseline:** sizes and boundaries are ablation knobs, not settled.

## 2026-11-17: corpus starts with MIT OCW via the Internet Archive
**Why:** clear CC BY-NC-SA license, and MIT's 2026 terms explicitly allow AI/ML use. Downloads are
direct (no YouTube scraping). Many lectures come with human transcripts, which gives free WER
references. **Gap:** lectures are mostly one speaker, so speaker attribution needs multi-speaker CC
sources too (still to be found; see PLAN M1).

## 2026-11-17: uv-managed Python 3.12 venv, torch 2.8 cu128
The system Python 3.13 has a half-installed faster-whisper (no ctranslate2). A locked project env makes
the build reproducible for anyone cloning the repo. 3.12 has the widest wheel coverage for the speech stack.
