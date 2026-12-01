"""Lecture video -> slide keyframes -> OCR text, aligned to the transcript timeline.

1. Sample one frame per `every` seconds with OpenCV and reduce each to a small blurred grayscale
   signature, so compression noise and the lecturer's small movements don't count as changes.
2. Split the timeline wherever consecutive signatures differ by more than `cut` (mean absolute
   difference, 0-255 scale); keep stretches that stay stable for at least `min_stable` seconds.
3. Keep the stretches whose middle frame looks like a slide (mostly bright, unsaturated background),
   which drops camera shots of the lecturer and the room.
4. Merge a stretch into the previous slide if it shows the same slide again (the video cut away and back).
5. OCR each slide's keyframe with PP-OCR models run through ONNX Runtime (RapidOCR).
"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel

SIG_SIZE = (160, 90)  # signature resolution (w, h); 16:9 like the videos


class Slide(BaseModel):
    index: int
    start: float
    end: float
    keyframe: str
    text: str = ""
    ocr_conf: float = 0.0
    appearances: list[tuple[float, float]] = []


@dataclass
class SlideParams:
    every: float = 1.0        # seconds between sampled frames
    cut: float = 6.0          # mean abs diff (0-255) above which the picture changed
    min_stable: float = 3.0   # seconds a picture must hold to count as a slide
    same_slide: float = 4.0   # mean abs diff below which two keyframes show the same slide
    bright: int = 170         # a "background" pixel is at least this bright...
    max_sat: int = 40         # ...and at most this saturated (HSV)
    min_background: float = 0.45  # fraction of background pixels for a frame to count as a slide
    # OCW videos are 480x360. Upscaling 2x before OCR restores most word spaces the recognizer otherwise
    # drops ("whatiscomputation"), at about 1.5x the OCR time (measured on 6.0001 L1, 2026-12-01).
    ocr_scale: float = 2.0


def signature(frame_bgr: np.ndarray) -> np.ndarray:
    import cv2
    g = cv2.cvtColor(cv2.resize(frame_bgr, SIG_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)


def is_slide(frame_bgr: np.ndarray, p: SlideParams) -> bool:
    import cv2
    hsv = cv2.cvtColor(cv2.resize(frame_bgr, SIG_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    background = (hsv[..., 2] >= p.bright) & (hsv[..., 1] <= p.max_sat)
    return float(background.mean()) >= p.min_background


def stable_segments(sigs: list[np.ndarray], times: list[float], p: SlideParams) -> list[tuple[int, int]]:
    """Index ranges [i, j] of consecutive samples with no cut between them, lasting >= min_stable seconds."""
    segs, start = [], 0
    for i in range(1, len(sigs) + 1):
        if i == len(sigs) or float(np.abs(sigs[i] - sigs[i - 1]).mean()) > p.cut:
            if times[i - 1] - times[start] + p.every >= p.min_stable:
                segs.append((start, i - 1))
            start = i
    return segs


def merge_repeats(segs: list[tuple[int, int]], sigs: list[np.ndarray], p: SlideParams) -> list[list[tuple[int, int]]]:
    """Groups slide segments so that a slide shown again right after a cut-away stays one slide."""
    groups: list[list[tuple[int, int]]] = []
    for s in segs:
        mid = sigs[(s[0] + s[1]) // 2]
        if groups:
            prev = groups[-1][-1]
            if float(np.abs(mid - sigs[(prev[0] + prev[1]) // 2]).mean()) < p.same_slide:
                groups[-1].append(s)
                continue
        groups.append([s])
    return groups


def sample(video: Path, every: float):
    """Yields (seconds, frame) roughly every `every` seconds. grab() skips decoding frames we don't keep."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * every))
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                yield i / fps, frame
        i += 1
    cap.release()


def ocr_text(ocr, image: np.ndarray) -> tuple[str, float]:
    """Runs OCR and joins lines top-to-bottom, left-to-right. Returns (text, mean confidence)."""
    result, _ = ocr(image)
    if not result:
        return "", 0.0
    lines = sorted(result, key=lambda r: (round(r[0][0][1] / 12), r[0][0][0]))  # ~12 px rows
    return "\n".join(r[1] for r in lines), float(np.mean([r[2] for r in result]))


def extract(video: Path, out_dir: Path, p: SlideParams | None = None, log=print) -> list[Slide]:
    import cv2
    from rapidocr_onnxruntime import RapidOCR

    p = p or SlideParams()
    t0 = time.perf_counter()
    # Pass 1 keeps only small signatures; full frames would be ~2 GB for a 50-minute lecture.
    times, sigs, slide_flags = [], [], []
    for t, frame in sample(video, p.every):
        times.append(t)
        sigs.append(signature(frame))
        slide_flags.append(is_slide(frame, p))
    t1 = time.perf_counter()

    segs = [s for s in stable_segments(sigs, times, p) if slide_flags[(s[0] + s[1]) // 2]]
    groups = merge_repeats(segs, sigs, p)

    # Pass 2 seeks back to just the keyframes (one per slide) at full resolution.
    out_dir.mkdir(parents=True, exist_ok=True)
    ocr = RapidOCR()
    cap = cv2.VideoCapture(str(video))
    slides = []
    for n, g in enumerate(groups):
        cap.set(cv2.CAP_PROP_POS_MSEC, times[(g[0][0] + g[0][1]) // 2] * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        path = out_dir / f"slide_{n:03d}.jpg"
        cv2.imwrite(str(path), frame)
        big = cv2.resize(frame, None, fx=p.ocr_scale, fy=p.ocr_scale, interpolation=cv2.INTER_CUBIC)
        text, conf = ocr_text(ocr, big)
        apps = [(times[a], times[b] + p.every) for a, b in g]
        slides.append(Slide(index=n, start=apps[0][0], end=apps[-1][1], keyframe=path.name,
                            text=text, ocr_conf=conf, appearances=apps))
    cap.release()
    t2 = time.perf_counter()
    dur = times[-1] + p.every if times else 0.0
    log(f"{video.name}: {len(times)} frames sampled in {t1 - t0:.1f}s ({dur / max(t1 - t0, 1e-9):.0f}x real time); "
        f"{len(segs)} stable slide shots -> {len(slides)} slides; OCR {t2 - t1:.1f}s")
    return slides


def slide_text_for(start: float, end: float, slides: list[Slide]) -> str:
    """Text of every slide on screen at any point during [start, end], in order, without repeats."""
    hits = [s for s in slides if any(a < end and b > start for a, b in s.appearances)]
    return "\n\n".join(s.text for s in hits if s.text)
