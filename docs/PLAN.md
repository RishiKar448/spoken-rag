# Plan

These are ten part-time weeks of milestones from the research report (`research_report_2026-11.md`). A
milestone is done only when its exit criterion has been measured and logged in RESULTS.md. Tick items
off as they land, and keep PROGRESS.md as the detailed log.

## M1. Corpus and ingestion (weeks 1-2)
- [x] Project skeleton, locked environment (uv), context files
- [x] Pipeline: archive.org -> 16 kHz wav -> faster-whisper (word timestamps, Silero VAD) -> pyannote -> word speakers -> chunks
- [x] Unit tests for speaker assignment and chunking
- [x] End-to-end run on real lectures (6.006 L1, L2 without diarization): 52x real-time ASR
- [ ] Diarization running (needs HF_TOKEN and accepted terms for pyannote/speaker-diarization-community-1)
- [ ] Corpus of about 30-50 OCW lectures (start with 6.006 Fall 2011) plus a few multi-speaker CC sources (seminars, panels or CC-licensed podcasts) so speaker attribution has something to show. Licenses must be checked one by one.
- [ ] ASR benchmark on about 1-2 h with a reference transcript (OCW provides human transcripts/captions for many lectures): WER and real-time factor for large-v3-turbo vs Parakeet-TDT-0.6B-v3, optionally against one hosted API
- **Exit:** a WER/RTFx table in RESULTS.md, with the whole corpus ingested.

## M1b. Lecture video vision: slides as a second retrieval signal (moved from stretch, 2026-12-01)
Many questions about lectures are about what was **on the slide**: code, formulas, definitions.
Speech alone misses that, and slide text also covers ASR errors on technical terms.
- [x] Slide detection with OpenCV: sampled frames -> blurred grayscale signatures -> cuts by mean
      absolute difference -> stable stretches -> slide vs camera-shot classifier -> merge a slide shown again after a cut-away
- [x] OCR of each slide keyframe with PP-OCR models on ONNX Runtime (RapidOCR); chunks carry the text of slides on screen while they were spoken
- [x] Unit tests for segmentation, merging and slide-to-chunk alignment
- [ ] **Detection eval:** hand-label slide-change times on 2-3 lectures and report precision/recall of
      detected changes within ±2 s; tune `cut`, `min_stable` and the slide classifier on one lecture, report on the others
- [ ] **OCR eval:** character error rate on about 50 hand-transcribed slide crops; compare RapidOCR (PP-OCR
      ONNX) against Tesseract and one small VLM (e.g. Qwen2.5-VL-3B) on accuracy vs latency
- [ ] Code-aware OCR cleanup: keep indentation and symbols on code slides (6.0001 is Python-heavy)
- [ ] Retrieval ablation in M3: transcript only vs transcript + slide text
- [ ] Use OCW's slide PDFs where they exist as ground truth for OCR, and as a cleaner text source
- [ ] Performance: frames per second for sampling + OCR on CPU vs GPU ONNX Runtime; INT8-quantized OCR models
- **Exit:** detection P/R, OCR CER table, and the retrieval gain from slide text, all in RESULTS.md.

## M2. Baseline RAG and golden eval set (week 3)
- [ ] Postgres + pgvector (docker compose), chunk table with embeddings (start with bge-base or Qwen3-Embedding-0.6B)
- [ ] Naive dense retrieval -> Claude answer with `search_result` citations -> cited chunk -> clip timestamps
- [ ] Eval set: split by episode (train/dev/test) **before** generating questions. Synthetic QA via an LLM with persona prompts, filtered, plus 150-300 hand-verified test questions and some real questions. Gold answers are stored as **time spans**, not chunk ids, so chunking strategies can be compared fairly.
- [ ] Metrics: Recall@k, MRR, nDCG@10 (ranx); faithfulness and answer relevance (LLM judge); timestamp hit rate within ±5, 10 and 30 s
- **Exit:** baseline numbers recorded before any improvement.

## M3. Retrieval improvements (weeks 4-5)
- [ ] BM25 (pg_textsearch or ParadeDB) plus dense, with reciprocal rank fusion
- [ ] Contextual Retrieval: an LLM-written context sentence per chunk (use prompt caching)
- [ ] Reranker (Qwen3-Reranker-0.6B or bge-reranker-v2-m3) on the top 50
- [ ] Error-analysis log: read failures and group them into categories
- **Exit:** an ablation table (each component on and off) with bootstrap CIs.

## M4. Fine-tuning (week 6)
- [ ] Train pairs from **train episodes only**, with hard negatives mined with a margin (podcast hosts repeat themselves)
- [ ] Fine-tune the embedder (sentence-transformers, MultipleNegativesRanking + Matryoshka) and a cross-encoder reranker on a Colab/Kaggle T4
- **Exit:** held-out-episode gains, plus a check that the general benchmark (NanoBEIR) didn't collapse.

## M5. Citations, abstention, speaker and cross-episode questions (week 7)
- [ ] Speaker-name resolution: LLM over intro turns plus a manual map, so SPEAKER_00 becomes a name
- [ ] Abstain when evidence is weak; measure abstention precision and recall on unanswerable questions
- [ ] Query router: speaker-scoped / temporal / multi-hop / global, as a plain Python tool loop
- **Exit:** timestamp hit rate, citation precision and abstention numbers.

## M6. Product and ops (weeks 8-9)
- [ ] FastAPI service, React player with transcript highlighting and clip buttons, streaming answers
- [ ] Tracing, p50/p95 latency, $ per query, $ per audio hour; an eval run in CI that fails on regression
- [ ] Deploy a demo (licensed corpus only)
- **Exit:** a live demo with latency and cost measured.

## M7. Write-up (week 10)
- [ ] README with an architecture diagram, results tables, tradeoffs and failure write-ups; a model card under CC BY-NC-SA
- [ ] Resume line made from measured numbers only

## Stretch (only if an ablation earns it)
LightRAG/GraphRAG for global questions, ColBERT, a Parakeet ASR path, VLM captioning of
diagrams on slides, multimodal (image) embeddings of slide keyframes.

## Feature list (what the finished project does)
1. Ingest any CC-licensed lecture or podcast: ASR with word timestamps, speakers, chunks. **(done, diarization untested)**
2. Lecture video: detect slides, OCR them, align them to speech. **(first version done)**
3. Hybrid search (BM25 + dense) over transcript and slide text, with Contextual Retrieval and a reranker.
4. Answers with per-claim citations: speaker, timestamp, slide, and a clip that plays at that moment.
5. Speaker-scoped and cross-episode questions ("what did X say about Y across lectures").
6. Abstains when the corpus doesn't contain the answer.
7. Fine-tuned embedder and reranker with held-out gains.
8. Published eval: retrieval, faithfulness, timestamp hit rate, slide detection and OCR accuracy, latency and cost.
9. Web UI: video player, transcript highlighting, slide strip, streaming answers; a public demo.
