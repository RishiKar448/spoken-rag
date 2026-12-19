"""Command line entry point: `uv run spokenrag <ingest|slides|index|search|ask|eval|demo|serve|corpus-archive> ...`."""
import argparse
import sys

from .ingest import extract_slides, ingest, load_corpus


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def query_commands(args):
    if args.cmd == "serve":
        import functools
        import http.server

        from . import config
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(config.ROOT / "docs" / "demo"))
        print(f"http://localhost:{args.port}  (Ctrl+C to stop)")
        return http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()
    from .index import Index
    if args.cmd == "index":
        ix = Index.build()
        ix.save()
        print(f"indexed {len(ix.passages)} passages from {len({p['episode'] for p in ix.passages})} episodes")
    elif args.cmd == "search":
        ix = Index.load()
        for i in ix.search(args.question, args.k):
            p = ix.passages[i]
            print(f"\n{p['episode']} {clock(p['start'])}-{clock(p['end'])}\n  {p['text'][:300]}...")
    elif args.cmd == "ask":
        from .answer import answer
        a = answer(args.question, Index.load(), args.k)
        for c in a.claims:
            print(c.text, f"[{c.source['episode']} {clock(c.source['start'])}]")
        if not a.found:
            print("Not found in these lectures.")
    elif args.cmd == "eval":
        from .evaluate import run
        run(answers=args.answers)
    elif args.cmd == "demo":
        from .demo import export
        export(Index.load())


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
    sub.add_parser("index", help="build the search index from every ingested episode")
    for name, text in (("search", "print the best passages for a question"), ("ask", "print a cited answer")):
        q = sub.add_parser(name, help=text)
        q.add_argument("question")
        q.add_argument("-k", type=int, default=5, help="passages to retrieve")
    ev = sub.add_parser("eval", help="score retrieval (and answers with --answers) on eval/questions.json")
    ev.add_argument("--answers", action="store_true", help="also generate and score answers (needs the LLM)")
    sub.add_parser("demo", help="export the static demo to docs/demo")
    srv = sub.add_parser("serve", help="open the demo locally")
    srv.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    if args.cmd == "corpus-archive":
        from .corpus import add, archive_episodes
        eps = archive_episodes(args.item, args.match, args.limit)
        print(f"added {add(eps)} of {len(eps)} episodes from {args.item}")
        return
    if args.cmd in ("index", "search", "ask", "eval", "demo", "serve"):
        return query_commands(args)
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
