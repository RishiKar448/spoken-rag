"""Speech recognition with word timestamps (faster-whisper; Silero VAD runs inside the batched pipeline)."""
import gc
import time

import numpy as np

from . import config
from .schema import Word


def transcribe(audio: np.ndarray, log=print) -> list[Word]:
    import torch
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute = config.ASR_COMPUTE if device == "cuda" else "int8"
    t0 = time.perf_counter()
    model = WhisperModel(config.ASR_MODEL, device=device, compute_type=compute)
    t1 = time.perf_counter()
    try:
        segments, _ = BatchedInferencePipeline(model).transcribe(
            audio, batch_size=config.ASR_BATCH, word_timestamps=True, language="en")
        # `segments` is a lazy generator: transcription actually runs inside this comprehension.
        words = [Word(text=w.word.strip(), start=w.start, end=w.end, prob=w.probability)
                 for s in segments for w in (s.words or []) if w.word.strip()]
        secs = len(audio) / 16_000
        log(f"ASR {config.ASR_MODEL} {compute} batch {config.ASR_BATCH} on {device}: model load {t1 - t0:.1f}s, "
            f"{secs / (time.perf_counter() - t1):.1f}x real time over {secs / 60:.1f} min")
        return words
    finally:
        # Free the GPU before diarization: only one model fits comfortably in 6 GB.
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
