from spokenrag.chunking import ChunkParams, chunk_transcript, sentences
from spokenrag.schema import Transcript, Word


def make_words(spec):
    """spec: list of (speaker, sentence_text); words are 0.3 s long with 0.1 s gaps."""
    words, t = [], 0.0
    for speaker, text in spec:
        for token in text.split():
            words.append(Word(text=token, start=t, end=t + 0.3, speaker=speaker))
            t += 0.4
    return words


def tr(words):
    return Transcript(episode_id="ep1", duration=words[-1].end, asr_model="test", words=words)


def test_sentences_split_on_punctuation_speaker_and_pause():
    words = make_words([("A", "One two. Three"), ("B", "four five")])
    words.append(Word(text="six", start=words[-1].end + 3.0, end=words[-1].end + 3.3, speaker="B"))
    got = [[x.text for x in s] for s in sentences(words, pause_break=1.5)]
    assert got == [["One", "two."], ["Three"], ["four", "five"], ["six"]]


def test_chunks_respect_max_words_and_never_split_sentences():
    words = make_words([("A", "a b c d e."), ("A", "f g h i j."), ("A", "k l m n o.")])
    chunks = chunk_transcript(tr(words), ChunkParams(max_words=10, min_words=1, overlap_sentences=0))
    assert [c.n_words for c in chunks] == [10, 5]
    assert chunks[1].text == "[A] k l m n o."


def test_chunk_times_and_ids_come_from_words():
    words = make_words([("A", "a b c.")])
    c = chunk_transcript(tr(words))[0]
    assert (c.chunk_id, c.start, c.end) == ("ep1-0000", 0.0, words[-1].end)


def test_speaker_change_starts_new_chunk_only_when_chunk_is_long_enough():
    words = make_words([("A", "a b c d e."), ("B", "yes."), ("A", "f g h.")])
    p = ChunkParams(max_words=100, min_words=50, overlap_sentences=0)
    [c] = chunk_transcript(tr(words), p)
    assert c.speakers == ["A", "B"]
    assert c.text == "[A] a b c d e. [B] yes. [A] f g h."

    split = chunk_transcript(tr(words), ChunkParams(max_words=100, min_words=3, overlap_sentences=0))
    assert [ch.speakers for ch in split] == [["A"], ["B", "A"]]


def test_overlap_carries_last_sentence_into_next_chunk():
    words = make_words([("A", "a b c."), ("A", "d e f."), ("A", "g h i.")])
    chunks = chunk_transcript(tr(words), ChunkParams(max_words=6, min_words=1, overlap_sentences=1))
    assert [c.text for c in chunks] == ["[A] a b c. d e f.", "[A] d e f. g h i."]


def test_oversized_sentence_becomes_its_own_chunk():
    words = make_words([("A", "a b."), ("A", " ".join("x" * 1 for _ in range(12)) + "."), ("A", "c d.")])
    chunks = chunk_transcript(tr(words), ChunkParams(max_words=5, min_words=1, overlap_sentences=1))
    assert [c.n_words for c in chunks] == [2, 12, 2]
