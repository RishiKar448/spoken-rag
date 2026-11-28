from spokenrag.align import assign_speakers
from spokenrag.schema import Turn, Word


def w(text, start, end):
    return Word(text=text, start=start, end=end)


def test_word_takes_speaker_with_most_overlap():
    turns = [Turn(speaker="A", start=0.0, end=1.2), Turn(speaker="B", start=1.2, end=3.0)]
    words = [w("hi", 0.1, 0.5), w("there", 1.0, 1.6), w("ok", 2.0, 2.4)]
    assert [x.speaker for x in assign_speakers(words, turns)] == ["A", "B", "B"]


def test_word_in_short_gap_takes_nearest_turn():
    turns = [Turn(speaker="A", start=0.0, end=1.0), Turn(speaker="B", start=5.0, end=6.0)]
    assert assign_speakers([w("um", 1.3, 1.5)], turns)[0].speaker == "A"


def test_word_far_from_any_turn_stays_unattributed():
    turns = [Turn(speaker="A", start=0.0, end=1.0)]
    assert assign_speakers([w("late", 9.0, 9.4)], turns)[0].speaker is None


def test_no_turns_leaves_words_unattributed():
    assert assign_speakers([w("solo", 0.0, 0.3)], [])[0].speaker is None


def test_input_words_are_not_mutated():
    words = [w("hi", 0.1, 0.5)]
    assign_speakers(words, [Turn(speaker="A", start=0.0, end=1.0)])
    assert words[0].speaker is None


def test_long_turn_many_turns_back_still_found():
    # A long turn followed by many short ones that start later but before the word ends.
    turns = [Turn(speaker="A", start=0.0, end=100.0)] + [Turn(speaker="B", start=50 + i, end=50.5 + i) for i in range(3)]
    assert assign_speakers([w("x", 10.0, 10.4)], turns)[0].speaker == "A"
