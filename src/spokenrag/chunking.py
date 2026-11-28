"""Turns a speaker-attributed word stream into retrieval chunks that keep exact timestamps.

Chunks are built from whole sentences and never cut a sentence in half. A speaker change starts a new
chunk once the current one is long enough, so short back-and-forth exchanges stay together. Word
counts stand in for tokens (about 1.3 tokens per English word).
"""
from dataclasses import dataclass

from .schema import Chunk, Transcript, Word

SENTENCE_END = (".", "?", "!")


@dataclass
class ChunkParams:
    max_words: int = 180
    min_words: int = 60
    overlap_sentences: int = 1
    # A pause this long ends a sentence even without punctuation (ASR often drops it in fast speech).
    pause_break: float = 1.5


def sentences(words: list[Word], pause_break: float) -> list[list[Word]]:
    """Splits words at sentence punctuation, speaker changes and long pauses."""
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if (nxt is None or w.text.rstrip().endswith(SENTENCE_END) or nxt.speaker != w.speaker
                or nxt.start - w.end >= pause_break):
            out.append(cur)
            cur = []
    return out


def render(sents: list[list[Word]]) -> str:
    """Chunk text with a speaker tag wherever the speaker changes, e.g. '[SPEAKER_00] So... [SPEAKER_01] Right.'"""
    parts, last = [], object()
    for s in sents:
        if s[0].speaker != last:
            parts.append(f"[{s[0].speaker or 'UNKNOWN'}]")
            last = s[0].speaker
        parts.append(" ".join(w.text.strip() for w in s))
    return " ".join(parts)


def chunk_transcript(tr: Transcript, p: ChunkParams | None = None) -> list[Chunk]:
    p = p or ChunkParams()
    sents = sentences(tr.words, p.pause_break)
    groups, cur, n = [], [], 0
    for s in sents:
        speaker_change = bool(cur) and s[0].speaker != cur[-1][0].speaker
        if cur and (n + len(s) > p.max_words or (speaker_change and n >= p.min_words)):
            groups.append(cur)
            cur = cur[-p.overlap_sentences:] if p.overlap_sentences else []
            # Drop the carried-over context if it alone would overflow the next chunk.
            if sum(map(len, cur)) + len(s) > p.max_words:
                cur = []
            n = sum(map(len, cur))
        cur.append(s)
        n += len(s)
    if cur:
        groups.append(cur)

    chunks = []
    for i, g in enumerate(groups):
        ws = [w for s in g for w in s]
        speakers = list(dict.fromkeys(w.speaker or "UNKNOWN" for w in ws))
        chunks.append(Chunk(chunk_id=f"{tr.episode_id}-{i:04d}", episode_id=tr.episode_id,
                            start=ws[0].start, end=ws[-1].end, speakers=speakers,
                            text=render(g), n_words=len(ws)))
    return chunks
