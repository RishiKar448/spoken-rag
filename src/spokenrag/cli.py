"""Command line entry point: `uv run spokenrag <ingest|slides|corpus-archive> ...`."""
import argparse
import sys

from .ingest import extract_slides, ingest, load_corpus


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spokenrag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="transcribe, diarize and chunk corpus episodes")
    ing.add_argument("episodes", nargs="*", help="episode ids from data/corpus.json")
    ing.add_argument("--all", action="store_true")
    ing.add_argument("--no-diarize", action="store_true", help="skip speaker diarization")
    sl = sub.add_parser("slides", help="detect and OCR lecture slides, then attach slide text to chunks")
    sl.add_argument("episodes", nargs="*", help="episode ids (must be ingested first)")
    sl.add_argument("--all", action="store_true")
    arc = sub.add_parser("corpus-archive", help="add a CC-licensed Internet Archive item's videos to data/corpus.json")
    arc.add_argument("item", help="archive.org identifier, e.g. MIT6.006F11")
    arc.add_argument("--match", default="", help="only files whose name contains this, e.g. _lec")
    arc.add_argument("--limit", type=int)
    args = ap.parse_args(argv)

    if args.cmd == "corpus-archive":
        from .corpus import add, archive_episodes
        eps = archive_episodes(args.item, args.match, args.limit)
        print(f"added {add(eps)} of {len(eps)} episodes from {args.item}")
        return
    corpus = load_corpus()
    chosen = corpus if args.all else [e for e in corpus if e.episode_id in set(args.episodes)]
    missing = set(args.episodes) - {e.episode_id for e in corpus}
    if missing or not chosen:
        sys.exit(f"unknown or no episode ids: {sorted(missing) or 'none given'}")
    for ep in chosen:
        if args.cmd == "ingest":
            ingest(ep, diarize=not args.no_diarize)
        else:
            extract_slides(ep)


if __name__ == "__main__":
    main()
