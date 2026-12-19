"""Exports the static demo: passages, int8 vectors, slide thumbnails and pre-generated cited answers.

The page searches in the visitor's browser, so it can be hosted free on any static host. Videos stream from
the Internet Archive. Answers for the sample questions are generated here, by the same code as `spokenrag ask`.
"""
import base64
import json

import numpy as np

from . import config
from .answer import answer
from .index import Index
from .ingest import load_corpus
from .slides import Slide

OUT = config.ROOT / "docs" / "demo"
SAMPLES = [
    "What is the difference between a list and a tuple?",
    "Why does changing one list sometimes change another one?",
    "How does bisection search find a square root so quickly?",
    "What is a base case in recursion?",
    "Why use a dictionary instead of two lists?",
    "What does self mean in a Python class?",
    "How do I train a neural network in PyTorch?",
]


def export(index: Index, with_answers: bool = True):
    import cv2
    OUT.mkdir(parents=True, exist_ok=True)
    used = {p["episode"] for p in index.passages}
    episodes = {e.episode_id: {"title": e.title, "video": e.media_url, "page": e.page_url, "license": e.license}
                for e in load_corpus() if e.episode_id in used}
    thumbs = OUT / "slides"
    thumbs.mkdir(exist_ok=True)
    for ep, info in episodes.items():
        path = config.SLIDES / ep / "slides.json"
        slides = [Slide(**s) for s in json.loads(path.read_text(encoding="utf-8"))] if path.exists() else []
        info["slides"] = []
        for s in slides:
            name = f"{ep}_{s.index:03d}.webp"
            img = cv2.imread(str(config.SLIDES / ep / s.keyframe))
            cv2.imwrite(str(thumbs / name), img, [cv2.IMWRITE_WEBP_QUALITY, 55])
            info["slides"].append({"img": name, "shown": s.appearances})
    passages = [{**p, "start": round(p["start"], 1), "end": round(p["end"], 1),
                 "sentences": [{"start": round(s["start"], 1), "end": round(s["end"], 1), "text": s["text"]}
                               for s in p["sentences"]]} for p in index.passages]
    vectors = np.clip(np.round(index.vectors * 127), -127, 127).astype(np.int8)
    data = {"dim": int(vectors.shape[1]), "model": config.EMBED_MODEL, "llm": config.LLM_MODEL, "episodes": episodes,
            "passages": passages, "vectors": base64.b64encode(vectors.tobytes()).decode()}
    (OUT / "index.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    if with_answers:
        out = []
        for q in SAMPLES:
            a = answer(q, index)
            out.append({"question": q, "claims": [{"text": c.text, "source": c.source} for c in a.claims]})
            print(f"{q}\n  " + ("\n  ".join(c.text for c in a.claims) or "not found in these lectures"))
        (OUT / "answers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(passages)} passages, {sum(len(e['slides']) for e in episodes.values())} slides -> {OUT}")
