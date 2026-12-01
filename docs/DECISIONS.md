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

## 2026-12-01: lecture slide vision moved into the core (was a stretch goal)
**Why:** many lecture questions are about what was on the slide (code, definitions, formulas), and
slide text also covers ASR errors on technical terms. It adds a computer-vision component that can be
measured on its own (detection recall against OCW's slide PDFs, OCR error rate).

**Detection: frame differencing on small blurred signatures, not PySceneDetect.** Each sampled frame
(1 fps) becomes a 160x90 blurred grayscale image; a cut is a mean absolute difference above 6 (0-255);
a slide must stay stable 3 s or more. This is about 40 lines, and it's tunable and testable without
video. PySceneDetect's content detector is the alternative to compare against if recall disappoints.
**Slide vs camera shot:** a frame counts as a slide if 45% or more of its pixels are bright and
unsaturated (white slide background). That's crude but measured: 0 camera shots were let through on
lecture 1. It will fail on dark-themed decks; the fix then is a small classifier trained on labelled keyframes.
**Repeats:** a slide shown again right after a cut-away to the lecturer merges into the same slide
(its `appearances` list keeps every time range), so chunks get its text whenever it was on screen.
**Two passes over the video:** pass 1 keeps only signatures; pass 2 seeks back to the few keyframes.
Keeping every frame would be about 2 GB per lecture.

**OCR: RapidOCR (PP-OCR detection + recognition as ONNX models on ONNX Runtime).** This runs on CPU
with no PaddlePaddle install (painful on Windows). The alternatives were Tesseract (weaker on
low-resolution slides) and a small VLM (better on layout, much slower); both are planned as an
accuracy-vs-latency comparison. Videos are 480x360, so keyframes are upscaled 2x (bicubic) before OCR.
On one slide this took OCR from 1.7 s to 2.6 s and restored most dropped word spaces. Known
issue: the default recognizer is trained mainly on Chinese and still drops some English spaces; try an English
PP-OCR recognition model next.
