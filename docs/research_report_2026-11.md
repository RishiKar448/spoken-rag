# Build the RAG system that publishes its own accuracy

Rishi should build an **eval-first, speaker-attributed, timestamp-cited QA system over an openly licensed lecture corpus (MIT OCW, optionally NPTEL), with podcasts as a secondary track**. The core of it should be things he already knows well: WhisperX or Parakeet ASR, pyannote community-1 diarization, slide OCR, Contextual Retrieval chunks in Postgres (pgvector plus BM25), a reranker he fine-tunes himself, and Claude's Citations API mapping each claim to a playable clip. Asking one video a question and getting a timestamp back is already free on YouTube and Spotify, and "chat with YouTube" repos are a portfolio cliché. What no product or open-source clone appears to offer is **published accuracy numbers, per-claim speaker plus timestamp citations across episodes, and slide-plus-speech lecture retrieval**. Those are the gaps to target. All of it fits his hardware: batched faster-whisper int8 transcribes 13 minutes of audio in 16 s with about 4.5 GB of VRAM on an 8 GB card. Small embedder and reranker fine-tunes take minutes to an hour on one GPU. The fine-tuning gains worth promising are **+5–10 points Recall@10/nDCG@10 for the embedder and +10–20 nDCG@10 for a reranker**, measured on held-out episodes. Larger claims on synthetic test sets will invite leakage questions. Some figures could not be checked live: Open ASR and MTEB leaderboard ranks, several framework versions, and some vendor prices. They are flagged where they appear.

## Single-episode Q&A is now free, so the edge is attribution, cross-episode reasoning and measured accuracy

The landscape moved fast in 2026. YouTube's Gemini "Ask" panel answers questions about the current video, often with timestamps that jump to the relevant moment ([Geekflare](https://geekflare.com/news/youtube-adds-gemini-ai-powered-ask-button/)). Conversational "Ask YouTube" search was reported rolling out to all mobile and TV users in October 2026 ([9to5Google](https://9to5google.com/2026/10/13/ask-youtube-rolls-out-on-mobile/)). Spotify announced podcast Q&A for Premium users in the US, Sweden and Ireland in May 2026 ([Spotify newsroom](https://newsroom.spotify.com/tag/ai); [TechCrunch](https://techcrunch.com/2026/05/22/spotifys-ai-bet-more-of-everything-less-of-what-you-want/)). Whether Spotify's answers carry timestamps or span episodes could not be confirmed. Snipd offers episode chat at about $6.99/mo, and one 2026 review notes it hallucinates on broad questions ([aiindigo](https://aiindigo.com/blog/turning-podcasts-into-knowledge-a-2026-review-of-snipd)). Podwise already lets users query **an entire library** ([toolmage](https://www.toolmage.com/en/tool/podwise/)), so "cross-episode search" alone is not novel. NotebookLM ingests YouTube sources with inline citations to the transcript ([Google](https://blog.google/technology/ai/notebooklm-audio-video-sources/)). A reported July 2026 rename to "Gemini Notebook" is unverified.

The open-source floor is lower still. LangChain's `YoutubeLoader` and LlamaIndex's `YoutubeTranscriptReader` turn the basic project into a few lines of code ([LangChain docs](https://docs.langchain.com/oss/python/integrations/document_loaders/youtube_transcript); [LlamaIndex](https://docs.llamaindex.ai/en/latest/api_reference/readers/youtube_transcript/)). GitHub is full of near-identical "AskYouTube"/"ChatYoutube" repos with single-digit stars ([example](https://github.com/up65akhil/AskYouTube)). The stronger references are yt-fts (about 1.8k stars) and YT-Navigator (about 400–500), and both star counts come from third parties ([dev.co](https://dev.co/ai/rag/yt-fts)). On the research side, VideoRAG and its LongerVideos benchmark of 134+ hours ([arXiv 2502.01549](https://arxiv.org/abs/2502.01549)), MaViLS ([arXiv 2409.16765](https://arxiv.org/pdf/2409.16765)) and M3AV ([arXiv 2403.14168](https://arxiv.org/html/2403.14168v2)) give external benchmarks that portfolio repos almost never use.

The gaps that remain line up with Rishi's dubbing-company skills. The first is speaker-attributed claims: "what did guest X say about Y across all episodes", with a clip for each claim. Doing that needs ASR, diarization and speaker-name resolution, which most RAG developers cannot build but he already has. The second is multi-hop and temporal questions across episodes. The third is slide-plus-speech retrieval for lectures. The fourth matters most: **published faithfulness and citation-accuracy numbers, which no product in this survey publishes**. This mirrors what hiring commentary rewards. Candidates stand out by documenting failures ("the first version retrieved garbage because my chunking was wrong") ([Reddit snapshot](https://reddit.sentinel-team.org/posts/1ps4yet/snapshots/2025-12-26T18%3A31%3A31.46825Z)) and by error-analysis-driven evals in the style of Hamel Husain and Shreya Shankar ([Lenny's Newsletter](https://www.lennysnewsletter.com/p/evals-error-analysis-and-better-prompts)). This evidence is anecdotal, not survey data, but it points the same way as everything else in this survey.

Licensing pushes in the same direction. The **MIT OCW terms (updated 08/11/2026) explicitly allow AI/ML use under CC BY-NC-SA 4.0**. Any model trained on OCW content must stay non-commercial and be released under a compatible license. Third-party material inside OCW is excluded ([MIT OCW Terms](https://ocw.mit.edu/pages/privacy-and-terms-of-use/)). NPTEL materials carry CC BY-SA notices, but the license should be checked per course ([NPTEL](https://nptel.ac.in/nptelbooks)). Scraping YouTube with yt-dlp or youtube-transcript-api reportedly conflicts with YouTube's developer policies and gets cloud IPs blocked ([issue #593](https://github.com/jdepoix/youtube-transcript-api/issues/593)). The policy text itself was only read via secondary sources. So the practical rule is to download OCW media from MIT or Internet Archive, run his own ASR, attribute every lecture, and release any fine-tuned retriever under CC BY-NC-SA. For podcasts, no research was done on CC-licensed show directories or fair use. The safe default is shows with explicit CC licenses or creator permission, short excerpts, and links back to the source rather than rehosted audio.

## A 6–8 GB GPU covers ingestion if each model gets the card to itself

**ASR.** WhisperX is maintained: v3.8.6 shipped on 25 May 2026, and 3.8.7rc1 on 26 Jun fixes Windows CUDA detection. That fix matters on Rishi's machine, so he should use the rc or WSL. Since 3.8.4, WhisperX also exposes a `progress_callback` that maps cleanly onto FastAPI job-status endpoints ([GitHub releases](https://github.com/m-bain/whisperX/releases)). faster-whisper is still at 1.2.1 (Oct 2025, MIT). Its own benchmark is the key VRAM data point: **large-v2 int8 with batch 8 takes 16 s for 13 minutes of audio at about 4.5 GB**, roughly 75 s per audio-hour ([PyPI](https://pypi.org/project/faster-whisper/)). The accuracy-per-VRAM alternative is **Parakeet-TDT-0.6B-v3**:

| | Parakeet-TDT-0.6B-v3 |
|---|---|
| License | CC-BY-4.0 |
| Open ASR average WER | about 6.3% |
| RTFx | about 3,300 |
| Timestamps | Native word timestamps, so no wav2vec2 alignment pass |
| Long audio | Up to 3 h with local attention |
| Language coverage | 25 European languages, so it does not help with Indian-language audio |

Source: [HF card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3).

The accuracy frontier has moved to speech-LLMs:

- **NVIDIA Nemotron 3.5 Transcribe** (28 Oct 2026, 30B MoE). NVIDIA reports 4.71% English mean WER, and it emits speaker-attributed words ([NVIDIA Research](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe/)). A third-party snippet says 5.33% instead. It will not fit on his card, except possibly as an aggressive GGUF quant, which is unverified.
- **Qwen3-ASR-1.7B** (Apache-2.0). It needs a separate forced aligner for word timestamps, and that aligner's license is unverified ([arXiv 2601.21337](https://arxiv.org/html/2601.21337)).

The live Open ASR Leaderboard did not render during research, so current ranks are **unverified**. The resume-grade move is to benchmark WhisperX large-v3-turbo against Parakeet v3 on his own corpus, reporting WER and RTFx, instead of quoting leaderboards.

**Diarization.** pyannote.audio 4.0 (29 Sep 2025; 4.0.4 on PyPI) ships the gated **community-1** pipeline. It beats 3.1 but trails the paid precision models clearly ([GitHub](https://github.com/pyannote/pyannote-audio); [PyPI](https://pypi.org/project/pyannote-audio/4.0.4/)):

| DER (%) | 3.1 | community-1 | precision-2 |
|---|---|---|---|
| AMI-IHM | 18.8 | 17.0 | 12.9 |
| VoxConverse | 11.2 | 11.2 | 8.5 |
| CALLHOME | 28.5 | 26.7 | 16.6 |

Hosted, pyannoteAI lists **€0.035/h for community-1 and about €0.11/h for Precision-3**, with €19/month of credit on the Developer plan ([pricing](https://www.pyannote.ai/pricing)). The mapping of prices to plan rows was inferred, so it should be checked. Running the Precision-3 API on a 5–10 h subset as an accuracy reference costs about one euro.

NVIDIA's Streaming Sortformer v2.1 is an alternative, but it is **capped at 4 speakers**. Its DER rises from about 6.7 to 22 to 41 on DIHARD III as the speaker count grows ([HF card](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)). That makes pyannote the safer default for panels and classroom Q&A.

For a hosted ASR baseline, batch STT costs roughly **$0.21–0.26/h** (AssemblyAI, Deepgram Nova-3, ElevenLabs Scribe v2). Those prices come from secondary sources and conflict with some vendor pages ([transcriptionindex](https://transcriptionindex.com/transcription-apis/)). No published end-to-end VRAM figure exists for WhisperX plus community-1 on a 6 GB card. Running ASR, alignment and diarization sequentially and freeing VRAM between them is the safe pattern. Bulk backfill goes to Colab or Kaggle T4s, whose late-2026 free quotas were not verified.

**Lecture slides.** The established pattern has three steps:

1. Detect slide changes with PySceneDetect, ffmpeg scene detection, or 1 fps SSIM/perceptual-hash dedup.
2. OCR one stable frame per slide.
3. Attach `slide_id, t_start, t_end, ocr_text` to the transcript chunks that overlap it in time.

MaViLS found **OCR is the strongest alignment signal**: 0.82 accuracy versus 0.56 for SIFT, at about 11x the speed ([Interspeech 2024](https://www.isca-archive.org/interspeech_2024/anderer24_interspeech.pdf); [arXiv](https://arxiv.org/pdf/2409.16765)). The OCR choices:

- **PP-OCRv5** has 5M parameters, runs on CPU and scores 0.067 on OmniDocBench (lower is better) ([CVPR 2026 notes](https://en.papernotes.org/CVPR2026/multimodal_vlm/pp-ocrv5_a_specialized_5m-parameter_model_rivaling_billion-parameter_vision-lang/)).
- **PaddleOCR-VL-1.5** (Jan 2026) handles harder layouts ([paddleocr.ai](https://www.paddleocr.ai/v3.5.0/index.html)).
- Small VLMs can caption equations and diagrams on Colab, but their versions, licenses and VRAM were not verified.

Indexing slide text has a second payoff. It recovers technical terms that ASR mangles, which is a hypothesis the eval should test directly.

## Contextual chunks, hybrid Postgres search and a reranker form the retrieval core

**Chunking** has the strongest evidence behind Anthropic's Contextual Retrieval. An LLM writes a context sentence that is prepended to each chunk, and the chunks are indexed with both embeddings and BM25. This **cut top-20 retrieval failures from 5.7% to 2.9% (−49%), and to about 1.9% (−67%) with reranking** ([Anthropic](https://anthropic.com/research/contextual-retrieval)). Prompt caching keeps it cheap. It was never tested on spoken transcripts, though. Its metric checks only whether the golden chunk was retrieved, not answer quality ([critique](https://medium.com/almond-ai/responding-to-anthropics-contextual-retrieval-for-rag-apps-why-context-is-not-all-you-need-af503985aa55)). Even so, it should transfer well to transcripts: pronoun-heavy "as I said earlier" chunks are exactly the case it fixes.

The recommended design below is inferred, not benchmarked, because no published study compares chunking strategies on spoken transcripts:

- Chunk on diarized speaker turns, merged to 200–400 tokens with one or two sentences of overlap. Split long lecture monologues on sentence boundaries plus topic shifts.
- Store `start_ms`/`end_ms` and offsets into the word-timestamp array on every chunk.
- Write each contextual prefix with the episode title, speaker name, chapter topic and time range. That is what makes "what did guest X say" retrievable when the chunk text never names X.
- Add RAPTOR-style episode and chapter summary nodes. RAPTOR gave +20 points absolute on QuALITY ([ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8a2acd174940dbca361a6398a4f9df91-Abstract-Conference.html)). Searching all levels together ("collapsed tree") generally beat tree traversal.
- Late chunking is a no-LLM-cost add-on worth about 3% relative nDCG@10 ([arXiv 2409.04701](https://arxiv.org/html/2409.04701v3)).

**Embeddings.** The default is **Qwen3-Embedding-0.6B**:

| | Qwen3-Embedding-0.6B |
|---|---|
| License | Apache-2.0 |
| Output dimensions | 1024 |
| Context | 32K |
| Matryoshka | Supported, so it can be truncated to 512–768 dims |
| Instructions | Instruction-aware; query instructions add 1–5% |
| MTEB English v2 | 70.70 (the 8B model scores 75.22) |

Source: [HF card](https://huggingface.co/Qwen/Qwen3-Embedding-8B).

Voyage 4 (15 Jan 2026) is the hosted alternative. It has 32K context, and all sizes share one embedding space, so he could index with voyage-4-large and query with voyage-4-lite ([Vercel](https://vercel.com/ai-gateway/models/voyage-4)). He should avoid NV-Embed-v2 and jina v3/v4 because their licenses are non-commercial ([Jina](https://jina.ai/models/jina-embeddings-v4/)). The live MTEB leaderboard could not be accessed, so whether Qwen3-Embedding still leads open models in November 2026 is **unverified**. That uncertainty is one more reason to report recall on his own golden set rather than quote MTEB rank.

**Storage and hybrid search.** Postgres fits his FastAPI/AWS background and turns speaker, date and episode filters into plain SQL. The pieces:

- **pgvector ≥0.8.2** for dense search. 0.8.2 patches CVE-2026-3172, and 0.8.4 (30 Jun 2026) fixes HNSW vacuum corruption ([PostgreSQL news](https://www.postgresql.org/about/news/pgvector-082-released-3245); [changelog](https://api.pgxn.org/src/vector/vector-0.8.4/CHANGELOG.md)).
- **A BM25 extension**, either:
  - Tiger Data's **pg_textsearch 1.0**, under the PostgreSQL license (31 Mar 2026) ([Tiger Data](https://www.tigerdata.com/blog/introducing-pg_textsearch-true-bm25-ranking-hybrid-retrieval-postgres)), or
  - ParadeDB pg_search 0.25.x, which is AGPL; its version is unverified ([PGXN](https://master.pgxn.org/dist/pg_search/0.25.2/META.json)).
- **RRF fusion written in SQL.**

If he would rather have a dedicated engine on the resume, **Qdrant 1.20** (22 Oct 2026) now scores BM25 natively on payload text indexes and fuses it with dense results in one query ([Qdrant](https://qdrant.tech/blog/qdrant-1.20.x/)). BM25 matters more here than in typical prose RAG, because transcripts are full of guest names and jargon that dense models handle poorly.

**Reranking.** The pipeline is BM25 + dense → RRF (k≈60) → top ~100 → cross-encoder → top ~8. The reranker options:

- **Qwen3-Reranker-0.6B/4B** (Apache-2.0) runs locally.
- **Cohere Rerank 4 Fast/Pro** is hosted (32K context; Pro is $0.0025/search on OpenRouter). It ranks #2 and #7 on the Agentset leaderboard as of July 2026 ([benchmarklist](https://benchmarklist.com/benchmarks/agentset_reranker_leaderboard/); [OpenRouter](https://openrouter.ai/compare/cohere/rerank-4-pro/qwen/qwen3-reranker-8b)). Its release date conflicts across sources, and the "Rerank 5" listings are unverified.
- ColBERT through PyLate or the new `MultiVectorEncoder` in sentence-transformers v6 is a stretch goal, not a requirement.

## Native citations turn every claim into a playable clip

**Claude's Citations API** solves the hardest part of grounded generation for this use case:

1. Pass each retrieved chunk as a `search_result` block. Its `source` is a stable chunk ID or deep link, such as `https://app/ep/123?t=754.2`.
2. Put each diarized utterance or sentence in its own text block within the chunk.
3. Claude returns answer text interleaved with citations. Each citation carries `cited_text` and start/end block indices, and the API **guarantees valid pointers to the provided documents** ([Search results docs](https://platform.claude.com/docs/en/build-with-claude/search-results); [Citations docs](https://platform.claude.com/docs/en/build-with-claude/citations)).
4. His code maps each block index to word-level `start_ms`/`end_ms` and renders a "▶ 12:34–12:58" button. The button sets `currentTime` on an HTML5 media element, or uses YouTube embed start/end parameters.

`cited_text` does not count toward output tokens. Citations work on all active models, including Opus, Sonnet and Haiku 5.5, and are generally available on Bedrock as well as the Claude API. One trap: **Citations cannot be combined with structured outputs; doing so returns a 400 error.** He has two options. He can use native citations, or he can use a JSON schema (`{answer, claims:[{text, chunk_ids, speaker}]}`) and validate it himself, checking that every ID was actually retrieved and running an NLI or judge check on each claim. The second option is provider-agnostic, and implementing both and comparing them would itself make a good eval row. Abstention should be enforced in code, not only in the prompt: return "not found in these episodes" when an answer has no citations or the top rerank score falls below a tuned threshold. He should then report precision and recall on unanswerable questions.

**Cross-episode reasoning.** Most "agentic" questions are really metadata problems. The recommended pattern, which is a design inference, has two parts.

The first part is a small router that classifies each question into one of five types:

| Question type | Handling |
|---|---|
| Single-fact | Hybrid retrieval plus rerank |
| Speaker-scoped | SQL `speaker = X`, then retrieve and group by episode |
| Temporal | Date filter, retrieve per period, then compare |
| Multi-hop | Decompose into sub-queries, retrieve in parallel, synthesize |
| Global/thematic | Search the RAPTOR-style summary nodes first |

The second part is a Claude tool-use loop over `search_chunks`, `search_summaries`, `list_episodes(filter)` and `get_neighbors(chunk_id)`. Each tool returns `search_result` blocks, so every hop stays citable. The retrieve → grade → re-query loop is the documented agentic-RAG shape ([TrueFoundry](https://www.truefoundry.com/es/blog/llamaindex-vs-langgraph)).

Graph RAG should be a measured stretch goal, not a default. On GraphRAG-Bench, **LightRAG used about 100k prompt tokens per question and GraphRAG global search about 331k, versus about 879 for vector RAG** ([beri.net](https://www.beri.net/article/graphrag-vs-vector-rag-indexing-query-cost-lightrag-lazygraphrag-2026)). Those figures and the versions (GraphRAG 3.3.0, LightRAG 1.5.7) come from a single secondary source. A Postgres entity-mention table answers "every time guest X mentioned company Y" with a join, at nearly zero cost. He should write the loop in plain Python with the Anthropic SDK rather than LangGraph 1.x or LlamaIndex 0.14.x. Those framework versions are third-party reports and unverified. Plain code keeps the retrieval logic visible to interviewers.

## The eval harness, not the chatbot, is the resume artifact

**No clean, downloadable podcast-RAG QA benchmark exists**, so building one is both necessary and a genuine contribution. The candidate datasets:

| Dataset | Status |
|---|---|
| Spotify Podcast Dataset | Effectively unavailable; Spotify no longer grants new access ([arXiv 2411.07892](https://arxiv.org/html/2411.07892v2)) |
| TREC Podcasts qrels | Depend on that corpus ([NIST](https://trec.nist.gov/data/podcast2021.html)) |
| **EduVidQA** (EMNLP 2025) | 5,252 QA pairs over 296 CS lectures; the closest external lecture-QA set ([arXiv 2509.24120](https://arxiv.org/abs/2509.24120)). Its license and video access need checking |
| Spoken-SQuAD | Tests robustness to ASR noise; license unconfirmed |
| LongVideoBench | Subtitle-based multiple-choice QA, CC-BY-NC-SA; a stretch "subtitle-only" track at most ([arXiv 2407.15754](https://arxiv.org/html/2407.15754)) |

**Building the custom set.** The pipeline is synthetic generation, then filtering, then human verification:

1. **Split before generating anything.** Hold out 15–20% of episodes, and ideally whole courses, before any generation. Splitting by chunk leaks neighbouring context into training.
2. **Generate one to three questions per chunk across types:** factoid, why/how, multi-hop across adjacent chunks, and "when did X say Y".
3. **Vary query personas** to avoid homogeneous queries ([CustomIR](https://arxiv.org/html/2510.21729v1)).
4. **Ban long verbatim overlap with the chunk**, so questions are not BM25-trivial.
5. **Filter** with an LLM judge, as Databricks did ([Databricks](https://www.databricks.com/en/blog/improving-retrieval-and-rag-embedding-model-finetuning)), plus round-trip retrievability checked by a model other than the one being evaluated.
6. **Human-verify 150–300 test questions** and report the reject rate.
7. **Add 50–100 human-written questions** to check that gains on synthetic questions transfer to real ones.

**Gold evidence format.** Gold evidence should be `[episode_id, t_start, t_end]`, not chunk IDs, so that different chunking strategies are compared fairly. TREC Podcasts set the precedent: 2-minute segments, graded relevance and nDCG ([TREC guidelines](https://trecpodcasts.github.io/participant-instructions-2021.html)).

**Timestamp metrics.** No standard timestamp-citation metric was found anywhere, so he defines his own. This is a novel, defensible contribution:

- **Hit rule:** a retrieved chunk counts as a hit when its overlap with the gold span has IoU ≥0.3.
- **Timestamp hit rate:** the share of answers whose citation falls inside the gold span, at ±0/15/30 s tolerance.
- **Citation precision:** the share of cited windows that NLI or a judge confirms actually support the claim.
- **Citation recall:** the share of claims that have at least one citation.
- **Episode-level vs segment-level recall:** report both.

**Tooling.** Deterministic retrieval metrics come from ranx/pytrec_eval: Recall@k, MRR and nDCG@10. Judged metrics come from **RAGAS 0.4.3** (its latest PyPI release, from January 2026) or **DeepEval 4.3.3** ([PyPI ragas](https://pypi.org/pypi/ragas/json); [PyPI deepeval](https://pypi.org/pypi/deepeval/json)). promptfoo or a pytest gate can serve as a CI regression check.

**Judge reliability.** LLM-judge reliability varies. GPT-4o support labels reached 72% agreement with post-edited human labels in TREC 2024 RAG ([arXiv 2504.15205](https://arxiv.org/abs/2504.15205v1)). An e-commerce study, by contrast, found only slight-to-fair agreement ([ACL MME 2026](https://aclanthology.org/2026.mme-main.12.pdf)). Researchers recommend reporting explicit inter-rater statistics such as Gwet's AC2 ([arXiv 2509.12382](https://arxiv.org/html/2509.12382v1)). So he should hand-label 100–200 answers and **report judge–human kappa next to every judge score**. He should also use a judge from a different model family than the generator. This single step separates the project from nearly every portfolio RAG. The ASR and diarization side gets its own small table: WER and DER on about 5 hours against a hosted API.

**Fine-tuning** should target retrieval, where gains are measurable and cheap. sentence-transformers is at **v6.2.0 (21 Oct 2026)**. v6.0 moved to transformers v5 with breaking changes, so he should pin both and read the migration guide. v6.2 adds `.merge()` for fusing base and fine-tuned models ([GitHub releases](https://github.com/UKPLab/sentence-transformers/releases)).

The recipe has two parts:

- **Embedder:** a 100–150M model (bge-base or ModernBERT-class) trained with MNRL wrapped in MatryoshkaLoss (the cached variant suits a 16 GB T4), plus hard negatives from `mine_hard_negatives`. Mining must use a margin, because hosts repeat themselves and naive mining labels true positives as negatives.
- **Reranker:** a small cross-encoder trained on negatives mined with the fine-tuned embedder.

The published reference points:

| Case study | Setup | Gain | Compute |
|---|---|---|---|
| Phil Schmid ([link](https://www.philschmid.de/fine-tune-embedding-model-for-rag)) | bge-base on 6.3k synthetic pairs | nDCG@10 0.768 → 0.825 at 768 dims; 0.644 → 0.789 at 64 dims; the 128-dim fine-tune beats the 768-dim baseline | ~3.5 min, ~$0.07 on an A10G |
| Cisco/NVIDIA ([link](https://blogs.cisco.com/ai/fine-tuning-embedding-models-for-enterprise-retrieval-a-practical-guide-with-nvidia-nemotron-recipe)) | 1B embedder, ~9.2k synthetic QA | Recall@10 +6.8 pts (+8.5%) | 2–5 h on an H200 |
| HF reranker blog ([link](https://huggingface.co/blog/train-reranker)) | ModernBERT-base cross-encoder, 578k pairs | nDCG@10 59.1 → 77.1 over the retriever, beating a 1.5B general reranker | ~30 min on an RTX 3090 |
| CustomIR ([link](https://arxiv.org/html/2510.21729v1)) | Small models on email/Slack | up to +2.3 Recall@10 | — |

None of these is on ASR-noisy conversational text, so transfer to podcasts is an assumption the project will test. Free-T4 training times are extrapolations, at roughly 2–4x the A10G/3090 figures. He should also report a NanoBEIR sanity check to show the fine-tune did not wreck general retrieval.

## Recommended architecture, milestones and the numbers to claim

The architecture uses the same Python/FastAPI/React/AWS stack he works in daily:

| Layer | Choice (Nov 2026) | Why / flag |
|---|---|---|
| Ingestion | RSS/OCW fetcher → ffmpeg 16 kHz → Silero VAD → WhisperX 3.8.7rc1 (large-v3-turbo int8) and Parakeet-TDT-0.6B-v3 as a benchmarked alternative → pyannote community-1 → speaker-name resolution (LLM over intro turns + manual map) | Idempotent, incremental re-index; FastAPI async jobs with `progress_callback` |
| Lecture video | PySceneDetect/SSIM keyframes → PP-OCRv5 (PaddleOCR-VL-1.5 for hard slides) → slide spans joined to chunks | OCR is the strongest MaViLS signal |
| Chunking | Speaker-turn + sentence chunks (200–400 tok) with Contextual Retrieval prefixes via prompt caching; episode/chapter summary nodes | Spoken-text benefit is untested; the ablation will measure it |
| Store | Postgres 17/18 + pgvector ≥0.8.4 (halfvec, MRL-truncated) + pg_textsearch; RRF in SQL; entity-mention table | Qdrant 1.20 is the alternative |
| Retrieval | Fine-tuned Qwen3-Embedding-0.6B or bge-base → hybrid → fine-tuned cross-encoder (Qwen3-Reranker / Cohere Rerank 4 Fast as baselines) | MTEB rank unverified |
| Generation | Claude Sonnet/Haiku 5.5 with `search_result` citations → block-to-timestamp map → clip buttons; abstain gate | Citations cannot be combined with structured outputs |
| Agent | Plain-Python router + tool loop (speaker/temporal/multi-hop/global) | LightRAG only if the eval shows a gain |
| Eval/ops | ranx + RAGAS/DeepEval, human-labelled judge calibration, CI gate, Langfuse/Phoenix traces, p50/p95 latency, $/query, $/audio-hour | Phoenix version unverified |
| Frontend/deploy | React/TS player with transcript highlighting and streaming answers; AWS (ECS/Lambda + RDS) or a cheap VPS | Public demo on the licensed corpus only |

A realistic plan with Claude Code runs about ten weeks part-time:

| Weeks | Milestone | Exit criterion |
|---|---|---|
| 1–2 | Corpus (~50–100 OCW lectures + a few CC podcasts), ingestion pipeline, ASR/diarization benchmark | WER/DER/RTFx table vs a hosted API on ~5 h |
| 3 | Naive baseline RAG plus golden eval set (synthetic + human-verified, episode-split) | Baseline Recall@k and faithfulness numbers recorded *before* improvements |
| 4–5 | Hybrid + Contextual Retrieval + reranker + slide OCR; error-analysis log | Ablation table with bootstrap CIs |
| 6 | Embedder and reranker fine-tuning on Colab/Kaggle | Held-out-episode gains plus a NanoBEIR check |
| 7 | Citations → clips, abstention, speaker-scoped/temporal/multi-hop router | Timestamp hit rate, citation precision, abstention P/R |
| 8–9 | React player UI, streaming, tracing, CI eval gate, deployment | Live demo; p95 latency and $/query |
| 10 | README with architecture diagram, tradeoffs, failure write-ups, and a model card under CC BY-NC-SA | A reviewer understands the project in 15 minutes |

The resume line should state absolute deltas against named baselines on held-out episodes, with the cost of running it alongside. A template of that shape is "Recall@5 0.62→0.84 via hybrid + fine-tuned retriever; citation accuracy 91% within ±10s; p95 1.8s; $0.002/query". The numbers in it are illustrative placeholders, not sourced results, so he must replace them with his **measured** values. The credible ranges from the evidence are:

- +5–10 points Recall@10/nDCG@10 from embedder fine-tuning.
- +10–20 nDCG@10 from a fine-tuned reranker over first-stage retrieval.
- Anthropic's −35% to −67% failure reductions as the expected direction for contextual and hybrid retrieval, not a promised size.

Gains above +25 points on a synthetic test set will read as leakage. The strongest supporting details are concrete, for example "judge–human κ=0.7 on 150 labels", "trained in 20 min on a free T4", "WER x% vs AssemblyAI at $0 vs $0.21/h", and "a 256-dim fine-tuned model matches the 768-dim baseline at one-third the index size".

## Conclusion

The center of gravity has shifted. In 2026, retrieval quality is mostly a solved recipe of contextual chunks, hybrid search and a reranker, and single-episode Q&A ships free inside YouTube and Spotify. What separates a junior engineer's project is no longer whether it answers questions. It is whether it can **prove how often its answers and timestamps are right**, and attribute each claim to the right speaker. Timestamp-citation accuracy has no standard metric and no public podcast QA benchmark exists, so Rishi can turn that missing yardstick into the contribution itself: a small, human-verified, episode-split benchmark with a defined timestamp metric is more novel than any model choice in the stack.

His dubbing background is an asymmetric advantage, not a footnote. Diarization, word alignment and speaker-name resolution are where text-only RAG developers fail. They are also where speaker-attributed cross-episode answers, the clearest product gap found, actually live. The main risks to manage are scope creep (GraphRAG, VLM captioning, ColBERT should stay stretch goals until an ablation earns them), licensing (OCW's non-commercial, ShareAlike clause extends to models trained on it), and version drift: sentence-transformers v6, transformers v5 and WhisperX on Windows all have breaking or platform-specific changes worth pinning on day one.
