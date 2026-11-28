"""Assigns a diarization speaker to every ASR word."""
from bisect import bisect_right

from .schema import Turn, Word

# A word that overlaps no turn takes the nearest turn's speaker only if that turn is this close (seconds).
MAX_GAP = 1.0


def assign_speakers(words: list[Word], turns: list[Turn]) -> list[Word]:
    """Returns copies of `words` with `speaker` set to the turn that overlaps each word most."""
    turns = sorted(turns, key=lambda t: t.start)
    starts = [t.start for t in turns]
    out = []
    for w in words:
        # Turns that can overlap w start before w ends; scan back from there until they end before w starts.
        i = bisect_right(starts, w.end)
        best, best_overlap = None, 0.0
        for t in turns[max(0, i - 8):i]:
            overlap = min(w.end, t.end) - max(w.start, t.start)
            if overlap > best_overlap:
                best, best_overlap = t, overlap
        if best is None and turns:
            mid = (w.start + w.end) / 2
            nearest = min(turns[max(0, i - 2):i + 2] or turns, key=lambda t: _gap(mid, t))
            if _gap(mid, nearest) <= MAX_GAP:
                best = nearest
        out.append(w.model_copy(update={"speaker": best.speaker if best else None}))
    return out


def _gap(x: float, t: Turn) -> float:
    return 0.0 if t.start <= x <= t.end else min(abs(x - t.start), abs(x - t.end))
