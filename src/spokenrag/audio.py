"""Media download and conversion to 16 kHz mono WAV, the input every speech model here expects."""
import subprocess
import time
from pathlib import Path

import httpx
import imageio_ffmpeg
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000


def download(url: str, dest: Path, tries: int = 30) -> Path:
    """Downloads to a .part file and resumes it after a dropped connection (archive.org drops many)."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        have = tmp.stat().st_size if tmp.exists() else 0
        try:
            with httpx.stream("GET", url, headers={"Range": f"bytes={have}-"} if have else {},
                              follow_redirects=True, timeout=30) as r:
                if r.status_code != 416:  # 416: the .part file is already complete
                    r.raise_for_status()
                    resumed = r.status_code == 206  # a server that ignores Range sends the whole file again
                    with open(tmp, "ab" if resumed else "wb") as f:
                        f.writelines(r.iter_raw())  # unbuffered, so a drop loses nothing already received
            tmp.replace(dest)
            return dest
        except httpx.TransportError:
            if attempt == tries - 1:
                raise
            time.sleep(min(2 ** attempt, 20))
    raise AssertionError("unreachable")


def to_wav(src: Path, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                    "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(dest)], check=True)
    return dest


def load(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    assert sr == SAMPLE_RATE and audio.ndim == 1, f"{path} must be 16 kHz mono"
    return audio
