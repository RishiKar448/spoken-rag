"""Paths and model choices. Secrets come from .env (see .env.example), never from code."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
CORPUS = DATA / "corpus.json"
MEDIA = DATA / "media"            # downloaded source files (gitignored)
AUDIO = DATA / "audio"            # 16 kHz mono WAV (gitignored)
TRANSCRIPTS = DATA / "transcripts"  # one JSON per episode
CHUNKS = DATA / "chunks"          # one JSONL per episode
SLIDES = DATA / "slides"          # per episode: slides.json + keyframe JPEGs
INDEX = DATA / "index"            # passages.json + vectors.npy (gitignored, rebuilt by `spokenrag index`)
EVAL = ROOT / "eval" / "questions.json"

ASR_MODEL = os.getenv("ASR_MODEL", "large-v3-turbo")
ASR_COMPUTE = os.getenv("ASR_COMPUTE", "int8_float16")
ASR_BATCH = int(os.getenv("ASR_BATCH", "8"))
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dimensions; small enough to run in the browser demo too
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3-1.7B")

HF_TOKEN = os.getenv("HF_TOKEN")
