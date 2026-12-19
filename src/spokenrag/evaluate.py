"""Scores retrieval and answers on eval/questions.json and writes results/eval.json.

Each question has gold time spans: where in which lecture the answer is said. Gold is a time, not a chunk id,
so the chunking can change without relabelling. A passage is a hit if it overlaps a gold span. Choices are made
on the dev split; the test split (other lectures) is only for reporting.
"""
import json
import time

import numpy as np

from . import config
from .index import Index, embed

MODES = ("bm25", "dense", "hybrid")
NEAR = 15.0  # a citation counts if it starts within this many seconds of a gold span


def is_hit(p: dict, gold: list[dict]) -> bool:
    return any(p["episode"] == g["episode"] and p["start"] < g["end"] and p["end"] > g["start"] for g in gold)


def is_near(source: dict, gold: list[dict], slack: float = NEAR) -> bool:
    return any(source["episode"] == g["episode"] and g["start"] - slack <= source["start"] <= g["end"] + slack
               for g in gold)


def first_hit(index: Index, q: dict, mode: str, depth: int = 10) -> int | None:
    """Rank (1-based) of the first correct passage in the top `depth`, or None."""
    for rank, i in enumerate(index.search(q["question"], depth, mode), 1):
        if is_hit(index.passages[i], q["gold"]):
            return rank
    return None


def summarize(ranks: list[int | None], seed: int = 0) -> dict:
    n = len(ranks)
    top5 = np.array([r is not None and r <= 5 for r in ranks], dtype=float)
    draws = np.random.default_rng(seed).integers(0, n, (5000, n))
    lo, hi = np.percentile(top5[draws].mean(axis=1), [2.5, 97.5])
    return {"n": n, "hit@1": sum(r == 1 for r in ranks) / n, "hit@3": sum(bool(r and r <= 3) for r in ranks) / n,
            "hit@5": float(top5.mean()), "hit@5_ci95": [float(lo), float(hi)],
            "mrr@10": sum(1 / r for r in ranks if r) / n}


def retrieval(questions: list[dict]) -> list[dict]:
    rows = []
    for slides in (False, True):
        index = Index.build(slides)
        for mode in MODES:
            for split in ("dev", "test"):
                qs = [q for q in questions if q["split"] == split and q["gold"]]
                ranks = [first_hit(index, q, mode) for q in qs]
                rows.append({"mode": mode, "slides": slides, "split": split, **summarize(ranks),
                             "missed": [q["id"] for q, r in zip(qs, ranks, strict=True) if not r or r > 5]})
    return rows


def score_answers(questions: list[dict], k: int = 5) -> dict:
    from .answer import answer, generate
    index = Index.load()
    generate("Say hi.", 4)  # load the model before timing
    embed(["warm up"])
    out = {}
    for split in ("dev", "test"):
        rows = []
        for q in (q for q in questions if q["split"] == split):
            t0 = time.perf_counter()
            a = answer(q["question"], index, k)
            sources = [c.source for c in a.claims]
            rows.append({"id": q["id"], "question": q["question"], "answerable": bool(q["gold"]), "answered": a.found,
                         "claims": [c.text for c in a.claims], "dropped": a.dropped, "raw": a.raw,
                         "cites_gold": any(is_near(s, q["gold"]) for s in sources),
                         "citations": len(sources), "citations_near_gold": sum(is_near(s, q["gold"]) for s in sources),
                         "seconds": round(time.perf_counter() - t0, 2)})
        yes, no = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
        secs = [r["seconds"] for r in rows]
        out[split] = {
            "answerable": len(yes), "answered": sum(r["answered"] for r in yes),
            "cites_gold": sum(r["cites_gold"] for r in yes),
            "unanswerable": len(no), "abstained": sum(not r["answered"] for r in no),
            "claims_kept": sum(len(r["claims"]) for r in rows), "claims_dropped": sum(len(r["dropped"]) for r in rows),
            "p50_s": float(np.percentile(secs, 50)), "p95_s": float(np.percentile(secs, 95)), "rows": rows}
    return out


def run(answers: bool = False):
    questions = json.loads(config.EVAL.read_text(encoding="utf-8"))
    path = config.ROOT / "results" / "eval.json"
    path.parent.mkdir(exist_ok=True)
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    res["retrieval"] = retrieval(questions)
    print(f"{'split':5} {'search':7} {'slides':6}  hit@1  hit@3  hit@5 (95% CI)        mrr@10")
    for r in sorted(res["retrieval"], key=lambda r: r["split"]):
        lo, hi = r["hit@5_ci95"]
        print(f"{r['split']:5} {r['mode']:7} {r['slides']!s:6}  {r['hit@1']:.2f}   {r['hit@3']:.2f}   "
              f"{r['hit@5']:.2f} ({lo:.2f}-{hi:.2f})   {r['mrr@10']:.2f}   n={r['n']}")
    if answers:
        res["answers"] = score_answers(questions)
        for split, a in res["answers"].items():
            print(split, {k: v for k, v in a.items() if k != "rows"})
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
