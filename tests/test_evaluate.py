from spokenrag.evaluate import is_hit, is_near, summarize

GOLD = [{"episode": "a", "start": 100, "end": 130}]


def test_hit_needs_the_same_lecture_and_overlapping_time():
    assert is_hit({"episode": "a", "start": 60, "end": 101}, GOLD)
    assert not is_hit({"episode": "b", "start": 60, "end": 140}, GOLD)
    assert not is_hit({"episode": "a", "start": 130, "end": 200}, GOLD)


def test_citation_may_start_just_before_the_span():
    assert is_near({"episode": "a", "start": 90}, GOLD) and not is_near({"episode": "a", "start": 60}, GOLD)


def test_summary_counts_ranks():
    s = summarize([1, 3, None, 8])
    assert (s["hit@1"], s["hit@3"], s["hit@5"]) == (0.25, 0.5, 0.5)
    assert abs(s["mrr@10"] - (1 + 1 / 3 + 1 / 8) / 4) < 1e-9
