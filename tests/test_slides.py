import numpy as np

from spokenrag.slides import Slide, SlideParams, merge_repeats, slide_text_for, stable_segments

P = SlideParams(every=1.0, cut=6.0, min_stable=3.0, same_slide=4.0)


def frames(levels):
    """One flat signature per sample, with brightness `level`; samples are 1 s apart."""
    return [np.full((90, 160), v, np.float32) for v in levels], [float(i) for i in range(len(levels))]


def test_cut_splits_and_short_stretches_are_dropped():
    sigs, times = frames([10, 10, 10, 10, 200, 200, 90, 90, 90])
    # 0-3 stable for 4 s, 4-5 only 2 s (dropped), 6-8 for 3 s
    assert stable_segments(sigs, times, P) == [(0, 3), (6, 8)]


def test_small_changes_do_not_split():
    sigs, times = frames([100, 102, 99, 101, 103])
    assert stable_segments(sigs, times, P) == [(0, 4)]


def test_same_slide_after_cutaway_is_merged():
    sigs, _ = frames([50] * 4 + [200] * 4 + [51] * 4)
    segs = [(0, 3), (8, 11)]  # the 200s were a camera shot, already filtered out as non-slide
    assert merge_repeats(segs, sigs, P) == [[(0, 3), (8, 11)]]


def test_different_slides_stay_separate():
    sigs, _ = frames([50] * 4 + [120] * 4)
    assert merge_repeats([(0, 3), (4, 7)], sigs, P) == [[(0, 3)], [(4, 7)]]


def test_slide_text_for_uses_every_appearance():
    s0 = Slide(index=0, start=0, end=100, keyframe="a.jpg", text="Recursion", appearances=[(0, 10), (90, 100)])
    s1 = Slide(index=1, start=20, end=30, keyframe="b.jpg", text="Base case", appearances=[(20, 30)])
    assert slide_text_for(92, 95, [s0, s1]) == "Recursion"
    assert slide_text_for(5, 25, [s0, s1]) == "Recursion\n\nBase case"
    assert slide_text_for(40, 50, [s0, s1]) == ""
