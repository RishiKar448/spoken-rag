"""Builds data/corpus.json entries from Internet Archive items (where MIT OCW mirrors its lecture videos)."""
import json
import re

import httpx

from . import config
from .schema import Episode


def archive_episodes(item: str, match: str = "", limit: int | None = None) -> list[Episode]:
    meta = httpx.get(f"https://archive.org/metadata/{item}", timeout=60).raise_for_status().json()
    if not meta:
        raise ValueError(f"archive.org item {item!r} not found")
    md = meta["metadata"]
    license_url = md.get("licenseurl") or ""
    if "creativecommons.org" not in license_url:
        raise ValueError(f"{item} has no Creative Commons license ({license_url!r}); not adding it")
    title = md.get("title") or item
    files = sorted(f["name"] for f in meta["files"]
                   if f["name"].endswith(".mp4") and match in f["name"] and not f["name"].endswith(".ia.mp4"))
    eps = []
    for name in files[:limit]:
        base = name.rsplit("/", 1)[-1]
        # "MIT6_006F11_lec01_300k.mp4" -> 1, "MIT6_0001F16_Lecture_01_300k.mp4" -> 1, "01.mp4" -> 1
        n = re.search(r"(?:lec|Lecture_)0*(\d+)", base, re.IGNORECASE) or re.match(r"0*(\d+)", base)
        num = n.group(1) if n else base.rsplit(".", 1)[0]
        eps.append(Episode(
            episode_id=f"{item.replace('.', '').lower()}-{num.zfill(2) if num.isdigit() else num}",
            title=f"{title}, lecture {num}", show=title,
            media_url=f"https://archive.org/download/{item}/{name}",
            page_url=f"https://archive.org/details/{item}",
            license=license_url,
            attribution=f"{title}. MIT OpenCourseWare, https://ocw.mit.edu. License: {license_url}",
        ))
    return eps


def add(eps: list[Episode]) -> int:
    """Appends episodes whose id isn't in the corpus yet; returns how many were added.

    The first episode with a given id wins. Files are sorted by name, so "Lecture_01_300k.mp4" comes
    before its "Lecture_01_exercise_01" clips, which share the lecture number and are dropped.
    """
    existing = json.loads(config.CORPUS.read_text(encoding="utf-8")) if config.CORPUS.exists() else []
    ids = {e["episode_id"] for e in existing}
    new = []
    for e in eps:
        if e.episode_id not in ids:
            ids.add(e.episode_id)
            new.append(e.model_dump())
    config.CORPUS.parent.mkdir(parents=True, exist_ok=True)
    config.CORPUS.write_text(json.dumps(existing + new, indent=2) + "\n", encoding="utf-8")
    return len(new)
