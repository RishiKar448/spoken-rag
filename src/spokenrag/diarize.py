"""Speaker diarization with pyannote community-1 (gated on Hugging Face: needs HF_TOKEN and accepted terms)."""
import gc

import numpy as np

from . import config
from .audio import SAMPLE_RATE
from .schema import Turn


def diarize(audio: np.ndarray, num_speakers: int | None = None) -> list[Turn]:
    import torch
    from pyannote.audio import Pipeline

    if not config.HF_TOKEN:
        raise RuntimeError("HF_TOKEN is not set; see .env.example")
    pipeline = Pipeline.from_pretrained(config.DIARIZATION_MODEL, token=config.HF_TOKEN)
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    try:
        # Passing the waveform in memory avoids pyannote's own decoder (torchcodec needs FFmpeg DLLs on Windows).
        out = pipeline({"waveform": torch.from_numpy(audio)[None], "sample_rate": SAMPLE_RATE},
                       num_speakers=num_speakers)
        # The exclusive annotation has no overlapping turns, which is what word-level attribution needs.
        ann = getattr(out, "exclusive_speaker_diarization", None) or getattr(out, "speaker_diarization", out)
        return [Turn(speaker=spk, start=seg.start, end=seg.end) for seg, _, spk in ann.itertracks(yield_label=True)]
    finally:
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
