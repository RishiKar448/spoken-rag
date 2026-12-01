"""Data model shared by every pipeline stage. Times are seconds from the start of the episode."""
from pydantic import BaseModel


class Word(BaseModel):
    text: str
    start: float
    end: float
    prob: float = 1.0
    speaker: str | None = None


class Turn(BaseModel):
    """One diarization turn: a stretch of audio attributed to a single speaker label."""
    speaker: str
    start: float
    end: float


class Transcript(BaseModel):
    episode_id: str
    duration: float
    asr_model: str
    diarization_model: str | None = None
    words: list[Word]
    turns: list[Turn] = []


class Chunk(BaseModel):
    chunk_id: str
    episode_id: str
    start: float
    end: float
    speakers: list[str]
    text: str
    n_words: int
    slide_text: str = ""  # OCR text of slides on screen while this chunk was spoken (lecture video only)


class Episode(BaseModel):
    """One entry in data/corpus.json. `license` and `attribution` are required: the corpus must stay legal to publish."""
    episode_id: str
    title: str
    show: str
    media_url: str
    page_url: str
    license: str
    attribution: str
    kind: str = "lecture"  # lecture | podcast
