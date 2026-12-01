"""Ingestion: corpus entry -> media -> 16 kHz WAV -> words -> speakers -> transcript JSON -> chunk JSONL.

Every stage writes its output to data/ and is skipped when that output already exists, so re-running
`spokenrag ingest --all` only processes new episodes. Delete an episode's files to redo it.
"""
import json
import time
from pathlib import Path

from . import audio, config
from .align import assign_speakers
from .chunking import ChunkParams, chunk_transcript
from .schema import Episode, Transcript


def load_corpus() -> list[Episode]:
    return [Episode(**e) for e in json.loads(config.CORPUS.read_text(encoding="utf-8"))]


def extract_slides(ep: Episode, log=print) -> Path:
    """Detects and OCRs the slides in an episode's video, then re-chunks it so chunks carry slide text."""
    from .slides import extract
    media = audio.download(ep.media_url, config.MEDIA / f"{ep.episode_id}{Path(ep.media_url).suffix or '.bin'}")
    out = config.SLIDES / ep.episode_id
    slides = extract(media, out, log=lambda m: log(f"{ep.episode_id}: {m}"))
    (out / "slides.json").write_text(json.dumps([s.model_dump() for s in slides], indent=2), encoding="utf-8")
    return ingest(ep, diarize=False, log=log)  # transcript is cached, so this only re-chunks


def ingest(ep: Episode, diarize: bool = True, log=print) -> Path:
    tr_path = config.TRANSCRIPTS / f"{ep.episode_id}.json"
    if not tr_path.exists():
        media = audio.download(ep.media_url, config.MEDIA / f"{ep.episode_id}{Path(ep.media_url).suffix or '.bin'}")
        wav = audio.to_wav(media, config.AUDIO / f"{ep.episode_id}.wav")
        samples = audio.load(wav)
        duration = len(samples) / audio.SAMPLE_RATE

        from .asr import transcribe
        words = transcribe(samples, log=lambda m: log(f"{ep.episode_id}: {m}"))
        log(f"{ep.episode_id}: {len(words)} words")

        turns, diar_model = [], None
        if diarize:
            from .diarize import diarize as run_diarization
            t0 = time.perf_counter()
            turns = run_diarization(samples)
            diar_model = config.DIARIZATION_MODEL
            words = assign_speakers(words, turns)
            log(f"{ep.episode_id}: diarization {len({t.speaker for t in turns})} speakers, "
                f"{duration / (time.perf_counter() - t0):.0f}x real time")

        tr = Transcript(episode_id=ep.episode_id, duration=duration, asr_model=config.ASR_MODEL,
                        diarization_model=diar_model, words=words, turns=turns)
        config.TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
        tr_path.write_text(tr.model_dump_json(), encoding="utf-8")

    tr = Transcript.model_validate_json(tr_path.read_text(encoding="utf-8"))
    chunks = chunk_transcript(tr, ChunkParams())
    slides_path = config.SLIDES / ep.episode_id / "slides.json"
    if slides_path.exists():
        from .slides import Slide, slide_text_for
        slides = [Slide(**s) for s in json.loads(slides_path.read_text(encoding="utf-8"))]
        chunks = [c.model_copy(update={"slide_text": slide_text_for(c.start, c.end, slides)}) for c in chunks]
        log(f"{ep.episode_id}: {sum(bool(c.slide_text) for c in chunks)}/{len(chunks)} chunks have slide text")
    config.CHUNKS.mkdir(parents=True, exist_ok=True)
    out = config.CHUNKS / f"{ep.episode_id}.jsonl"
    out.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
    log(f"{ep.episode_id}: {len(chunks)} chunks -> {out.relative_to(config.ROOT)}")
    return out
