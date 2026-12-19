from spokenrag.index import BM25, rrf, tokenize


def test_tokenize_drops_stopwords_and_plural_s():
    assert tokenize("What are the Loops in a class?") == ["loop", "class"]


def test_bm25_prefers_the_passage_with_the_rare_word():
    docs = [tokenize(t) for t in ("python code runs", "python recursion calls itself", "python code again")]
    s = BM25(docs).scores(tokenize("python recursion"))
    assert s.argmax() == 1 and s[0] < s[1]


def test_bm25_scores_zero_without_shared_words():
    assert BM25([["loop"], ["class"]]).scores(["dictionary"]).tolist() == [0, 0]


def test_rrf_rewards_agreement_between_rankings():
    assert rrf([[1, 2, 3], [2, 4, 1]])[0] == 2   # ranks 2 and 1 beat ranks 1 and 3
