"""Command-line entrypoint for visgrep."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from visgrep import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visgrep",
        description=(
            "Zero-OCR local visual grep for scanned PDFs, financial charts & slides "
            "(1-bit multi-vector index, ~11.5KB/page)."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"visgrep {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")

    index_cmd = subparsers.add_parser(
        "index",
        help="Build or incrementally update a compact 1-bit visual index for PDFs.",
    )
    index_cmd.add_argument("target", type=Path, help="PDF file or directory to index.")
    index_cmd.add_argument(
        "--model",
        default="joey-zhou/colqwen35-nano-zh-0.8b",
        help="Apache-2.0 visual retrieval model ID or local path.",
    )

    search_cmd = subparsers.add_parser(
        "search",
        help="Search indexed documents visually with bitwise Hamming MaxSim.",
    )
    search_cmd.add_argument("target", type=Path, help="Indexed PDF file or directory.")
    search_cmd.add_argument("query", help="Natural language visual query (EN / ZH).")
    search_cmd.add_argument("-k", "--top-k", type=int, default=5, help="Number of page hits.")
    search_cmd.add_argument(
        "--preview",
        action="store_true",
        help="Open zero-dependency browser red-gold heatmap preview.",
    )
    search_cmd.add_argument("--json", action="store_true", help="Emit JSON output.")

    serve_cmd = subparsers.add_parser(
        "serve",
        help="Launch the local loopback visual heatmap preview UI.",
    )
    serve_cmd.add_argument("target", type=Path, help="Indexed PDF file or directory.")
    serve_cmd.add_argument("--port", type=int, default=8765, help="Loopback port (127.0.0.1).")

    info_cmd = subparsers.add_parser(
        "info",
        help="Inspect local .visgrep index stats and footprint.",
    )
    info_cmd.add_argument("target", type=Path, nargs="?", default=Path("."), help="Target path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "index":
        print(f"[visgrep] Indexing target={args.target} with model={args.model} (M1 engine pending).")
        return 0
    if args.command == "search":
        print(
            f"[visgrep] Visual search query={args.query!r} in target={args.target} "
            f"(top_k={args.top_k}, preview={args.preview}) (M1–M2 engine pending)."
        )
        return 0
    if args.command == "serve":
        print(
            f"[visgrep] Local heatmap preview server for {args.target} "
            f"on http://127.0.0.1:{args.port} (M2 UI pending)."
        )
        return 0
    if args.command == "info":
        print(f"[visgrep] Index stats for {args.target} (M1 store pending).")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
