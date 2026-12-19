# Spoken RAG

Ask a question about a 12-lecture MIT programming course and get an answer cited to the second it was said. Each
citation plays the lecture video from that moment, next to the slide that was on screen.

It runs on one laptop with open models: no API key, no database and no paid service.

## How it works

```
lecture video ─┬─> speech to text, with a time for every word (faster-whisper) ─┐
               └─> find the slides (OpenCV) and read them (PP-OCR on ONNX) ─────┴─> 553 timestamped passages
                                                                                             │
question ─> keyword search (BM25) + meaning search (embeddings), merged by rank <────────────┘
                │
                └─> top 5 passages ─> small local LLM writes 1-3 sentences
                                              │
                        code finds the lecture moment closest to each sentence
                        close enough: cite it      not close enough: remove it
```

- **Search** is about 100 lines of plain Python ([index.py](src/spokenrag/index.py)): BM25, embeddings and
  reciprocal rank fusion, without a RAG framework.
- **The LLM never chooses its own citations** ([answer.py](src/spokenrag/answer.py)). Asked to cite, the small model
  often pointed at the wrong sentence or at none. Now it only writes, and code attaches the evidence.
- **It can say "not found"** when a question is off topic or nothing supports the answer.
- **The demo page needs no server.** The same search runs in the browser ([search.js](docs/demo/search.js)), and a
  test checks that both versions rank passages the same way.

## Results

Measured on 54 questions: 44 the lectures answer and 10 they don't. Settings were chosen on the odd-numbered lectures
(dev); these are the even-numbered ones (test). Details and failures: [docs/RESULTS.md](docs/RESULTS.md).

| Test questions | Result |
|---|---|
| A correct passage is in the top 5 | 21 / 22 |
| A correct passage is ranked first | 15 / 22 |
| Question gets an answer | 21 / 22 |
| Answer cites a moment marked correct in the answer key | 14 / 22 |
| Off-topic question is refused | 4 / 5 |
| Time per question (RTX 4050 laptop, 6 GB) | 4.1 s median |

**Read these with care.** The test set is small, and its questions and answer key were written with an AI assistant
and have not been checked by a second person yet. The citation check measures similarity, not truth, so a wrong
sentence that sounds like the lecture can still get through.

## Try it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv installs it). The demo page is already built:

```bash
git clone https://github.com/RishiKar448/spoken-rag.git
cd spoken-rag
python -m http.server 8000 --directory docs/demo     # then open http://localhost:8000
```

The sample questions show answers written in advance; any other question shows the matching moments. For written
answers to your own questions, build the index. An NVIDIA GPU with 6 GB is enough.

```bash
uv sync
uv run spokenrag ingest --all --no-diarize    # download and transcribe the 12 lectures (about 1.2 GB)
uv run spokenrag slides --all                 # find and read the slides, about 2 min per lecture
uv run spokenrag index
uv run spokenrag ask "Why can't I change a letter in a string?"
```

| Command | What it does |
|---|---|
| `uv run spokenrag search "..."` | Show the best passages without the LLM |
| `uv run spokenrag eval --answers` | Re-run the evaluation and write `results/eval.json` |
| `uv run spokenrag demo` | Rebuild the demo page's data |
| `uv run pytest` | Run the tests (no GPU or network needed) |

## Not done yet
- Telling speakers apart: the code is there, but it hasn't been run or measured, and these lectures have one main speaker each.
- Checking whether the lecture really supports a sentence, rather than only resembling it.
- A larger test set checked by people.

## Data and license
The lectures are MIT OpenCourseWare 6.0001, *Introduction to Computer Science and Programming in Python*, Fall 2016
(Ana Bell, Eric Grimson, John Guttag), from the Internet Archive under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The transcripts, slide images and other derived
data in `docs/demo` and `results` are shared under the same license, for non-commercial use. The code is MIT licensed.
This project is not affiliated with MIT.
