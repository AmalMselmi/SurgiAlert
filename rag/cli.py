"""Command line of the retrieval system.

    python -m rag.cli search      find candidate documents
    python -m rag.cli download    download the approved ones
    python -m rag.cli index       create the embeddings
    python -m rag.cli ask "question" [--topic kidney] [--retrieval-only]
    python -m rag.cli eval        measure retrieval quality
"""
from __future__ import annotations

import argparse
import logging
import sys
import textwrap

import httpx

from rag import config, corpus
from rag.chunking import build_chunks
from rag.evaluate import evaluate, load_questions
from rag.guidance import answer_question, retrieve_medical_guidance
from rag.ollama import Ollama, OllamaError
from rag.store import VectorStore, build_index


def _web() -> httpx.Client:
    return httpx.Client(timeout=60, follow_redirects=True,
                        headers={"User-Agent": "SurgiAlert-student-project"})


def do_search(_args) -> None:
    with _web() as client:
        table = corpus.search_candidates(client, corpus.read_sources())
    corpus.write_sources(table)
    print(f"{len(table)} rows in {config.SOURCES_CSV}. Open each url, read the abstract, "
          "and write yes in the 'approved' column for 20-30 documents.")


def do_download(_args) -> None:
    table = corpus.read_sources()
    if corpus.approved(table).empty:
        sys.exit("No approved documents. Write yes in the 'approved' column first.")
    with _web() as client:
        table, failures = corpus.download(client, table)
    corpus.write_sources(table)
    corpus.write_report(table)
    print(f"Downloaded {len(corpus.approved(table)) - len(failures)} documents.")
    for failure in failures:
        print("FAILED", failure)
    print(corpus.approved(table)["topic"].value_counts().to_string())


def do_index(_args) -> None:
    sources = corpus.approved(corpus.read_sources())
    sources = sources[sources["retrieved"] != ""]
    if sources.empty:
        sys.exit("Nothing to index. Run: python -m rag.cli download")
    chunks = build_chunks(sources)
    print(f"Embedding {len(chunks)} passages from {len(sources)} documents...")
    build_index(chunks, Ollama())
    print(f"Index saved in {config.INDEX_DIR}")


def do_ask(args) -> None:
    ollama = Ollama()
    store = VectorStore(config.INDEX_DIR, ollama)
    if args.retrieval_only:
        result = retrieve_medical_guidance(args.question, store, args.topic)
    else:
        result = answer_question(args.question, store, ollama, args.topic)
    print(f"\nSTATUS: {result['status']}")
    if result.get("message"):
        print(result["message"])
    for statement in result.get("statements", []):
        refs = "".join(f"[{s}]" for s in statement["sources"])
        print(textwrap.fill(f"- {statement['text']} {refs}", 90))
        print(textwrap.fill(f'  quote: "{statement["quote"]}"', 90, subsequent_indent="  "))
    for item in result.get("rejected", []):
        print(f"REJECTED ({item['reason']}): {item['text']}")
    for p in result["passages"]:
        print(f"\n[{p['ref']}] score {p['score']:.3f} | {p['title']} ({p['published']})")
        print(f"    section: {p['section']} | {p['license']} | {p['url']}")
        if args.retrieval_only:
            print(textwrap.fill(p["text"][:600], 90, initial_indent="    ",
                                subsequent_indent="    "))


def do_eval(_args) -> None:
    store = VectorStore(config.INDEX_DIR, Ollama())
    for name, row in evaluate(store, load_questions()).items():
        print(f"{name:<17} hit@1 {row['hit@1']} | hit@{config.TOP_K} {row[f'hit@{config.TOP_K}']} "
              f"| MRR {row['mrr']} | threshold {row['threshold']:.3f} "
              f"| balanced accuracy {row['balanced_accuracy']}")
    print(f"report: {config.EVAL_REPORT}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SurgiAlert retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("search", do_search), ("download", do_download),
                           ("index", do_index), ("eval", do_eval)):
        commands.add_parser(name).set_defaults(function=function)
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--topic", choices=list(config.TOPIC_QUERIES))
    ask.add_argument("--retrieval-only", action="store_true")
    ask.set_defaults(function=do_ask)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        args.function(args)
    except (OllamaError, FileNotFoundError, ValueError, RuntimeError, httpx.HTTPError) as error:
        sys.exit(f"ERROR: {error}")


if __name__ == "__main__":
    main()