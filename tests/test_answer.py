from types import SimpleNamespace

import numpy as np

from spokenrag import answer as A

SENTENCES = [{"start": 1.0, "end": 2.0, "text": "tuple immutable"}, {"start": 3.0, "end": 4.0, "text": "list mutable"}]
PASSAGE = {"episode": "e", "text": "tuple immutable list mutable", "slide": "", "sentences": SENTENCES}
WORDS = ["tuple", "immutable", "list", "mutable", "java"]


def fake_embed(texts):
    """One dimension per known word, so similarity means shared words."""
    v = np.array([[float(w in t.lower().split()) for w in WORDS] for t in texts]) + 1e-6
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def ask(monkeypatch, question, reply, size=1):
    monkeypatch.setattr(A, "embed", fake_embed)
    monkeypatch.setattr(A, "MIN_QUESTION", 0.3)
    monkeypatch.setattr(A, "MIN_SUPPORT", 0.6)
    monkeypatch.setattr(A.stretches, "__defaults__", (size,))
    index = SimpleNamespace(passages=[PASSAGE], vectors=fake_embed([PASSAGE["text"]]), search=lambda q, k: [0])
    return A.answer(question, index, llm=lambda prompt: reply)


def test_each_claim_is_cited_to_its_own_moment(monkeypatch):
    a = ask(monkeypatch, "tuple or list", "A tuple is immutable here. A list is mutable here.")
    assert [c.source["start"] for c in a.claims] == [1.0, 3.0]


def test_unsupported_claim_is_removed(monkeypatch):
    a = ask(monkeypatch, "tuple or list", "A tuple is immutable here. Also java is popular.")
    assert len(a.claims) == 1 and a.dropped == ["Also java is popular."]


def test_off_topic_question_never_reaches_the_llm(monkeypatch):
    a = ask(monkeypatch, "java", "A tuple is immutable here.")
    assert not a.found and a.raw == ""


def test_llm_can_say_not_found(monkeypatch):
    assert not ask(monkeypatch, "tuple", "That is NOT_FOUND.").found


def test_overlapping_passages_give_each_stretch_once():
    assert len(A.stretches([PASSAGE, PASSAGE], 1)) == 2


def test_split_claims_keeps_code_with_dots_whole():
    assert A.split_claims("Use l.append(x) to add items. It changes the list.") == [
        "Use l.append(x) to add items.", "It changes the list."]
