"""Cited answers: the LLM writes plain sentences, then code finds the lecture moment that supports each one.

The LLM is not asked for citations: a small model cites the wrong sentence or none at all (docs/RESULTS.md has the
numbers). Instead each sentence it writes is compared, by embedding, with every stretch of the retrieved passages.
The closest stretch becomes the citation, and a sentence with nothing close enough is removed. If the question
itself is far from everything retrieved, or no sentence survives, the answer is "not found in these lectures".
"""
import re
from dataclasses import dataclass, field

from . import config
from .index import QUERY_PREFIX, Index, embed

NOT_FOUND = "NOT_FOUND"
# Cosine similarities, chosen on the dev questions only.
MIN_QUESTION = 0.65 # question vs the closest retrieved passage
MIN_SUPPORT = 0.74   # written sentence vs the stretch of lecture it is cited to
STRETCH = 3         # lecture sentences per stretch: one spoken sentence is often too short to carry a whole claim

PROMPT = """Answer the question using only the lecture excerpts below.
Rules:
- Write 1 to 3 short sentences in plain English. Answer directly; don't mention the excerpts.
- If the excerpts do not answer the question, reply with exactly {not_found} and nothing else.

Lecture excerpts:
{context}

Question: {question}"""


@dataclass
class Claim:
    text: str
    source: dict  # {"episode", "start", "end", "text"}
    score: float


@dataclass
class Answer:
    question: str
    claims: list[Claim]
    passages: list[dict]
    raw: str = ""
    dropped: list[str] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.claims)


def split_claims(raw: str) -> list[str]:
    """Sentences of the LLM's text. Splits only before a capital or a quote, so "l.append" stays whole."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'`])", raw.strip()) if len(s.split()) >= 3]


def stretches(passages: list[dict], size: int = STRETCH) -> list[dict]:
    """Every run of `size` neighbouring sentences in the passages, with its time range."""
    out = {}
    for p in passages:
        s = p["sentences"]
        for i in range(max(1, len(s) - size + 1)):
            run = s[i:i + size]
            if run:  # keyed by time, because neighbouring passages share a sentence
                out[p["episode"], run[0]["start"], run[-1]["end"]] = {
                    "episode": p["episode"], "start": run[0]["start"], "end": run[-1]["end"],
                    "text": " ".join(x["text"] for x in run)}
    return list(out.values())


def attribute(claims: list[str], evidence: list[dict]) -> list[Claim]:
    """Pairs each claim with its most similar stretch of lecture."""
    if not claims or not evidence:
        return []
    sims = embed(claims) @ embed([e["text"] for e in evidence]).T
    return [Claim(c, evidence[int(row.argmax())], float(row.max())) for c, row in zip(claims, sims, strict=True)]


_llm = None


def generate(prompt: str, max_new_tokens: int = 150) -> str:
    """A small open model run locally: no API key, no cost. Greedy decoding, so reruns give the same text."""
    global _llm
    import torch
    if _llm is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
        _llm = AutoTokenizer.from_pretrained(config.LLM_MODEL), model
    tok, model = _llm
    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    x = tok(chat, return_tensors="pt").to(model.device)
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                           top_k=None, pad_token_id=tok.eos_token_id)
    return tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def answer(question: str, index: Index, k: int = 5, llm=generate) -> Answer:
    ids = index.search(question, k)
    passages = [index.passages[i] for i in ids]
    if not ids or float((index.vectors[ids] @ embed([QUERY_PREFIX + question])[0]).max()) < MIN_QUESTION:
        return Answer(question, [], passages)  # off topic: don't spend time on the LLM
    raw = llm(PROMPT.format(not_found=NOT_FOUND, question=question, context="\n\n".join(p["text"] for p in passages)))
    if NOT_FOUND in raw:
        return Answer(question, [], passages, raw)
    claims = attribute(split_claims(raw), stretches(passages))
    return Answer(question, [c for c in claims if c.score >= MIN_SUPPORT], passages, raw,
                  [c.text for c in claims if c.score < MIN_SUPPORT])
