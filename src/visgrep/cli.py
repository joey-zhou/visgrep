"""Command-line entrypoint for visgrep."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from visgrep import __version__
from visgrep.encoder import (
    DEFAULT_MODEL_ID,
    LicenseViolationError,
    ModelAccessError,
    VisualEncoder,
)
from visgrep.gallery import export_gallery
from visgrep.mcp import serve_mcp_stdio
from visgrep.preview import PreviewServer, serialize_search_response
from visgrep.render import (
    DEFAULT_PATCH_BUDGET,
    discover_documents,
    plan_incremental_changes,
    render_document_pages,
    resolve_target_root,
)
from visgrep.search import search_index
from visgrep.store import BinaryIndexStore, pack_binary


def _supports_color() -> bool:
    return sys.stdout.isatty()


def _fmt_bytes(num_bytes: float) -> str:
    if num_bytes < 1024:
        return f"{num_bytes:.0f} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024**3:
        return f"{num_bytes / (1024**2):.2f} MB"
    return f"{num_bytes / (1024**3):.2f} GB"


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
        help="Build or incrementally update a 1-bit visual index for PDFs and images.",
    )
    index_cmd.add_argument(
        "target",
        type=Path,
        help="PDF/image file or directory (.pdf, .png, .jpg, .jpeg, .webp).",
    )
    index_cmd.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Apache-2.0 visual retrieval model ID or local path (default: {DEFAULT_MODEL_ID}).",
    )
    index_cmd.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cuda, mps, or cpu.",
    )
    index_cmd.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override page encoding batch size.",
    )
    index_cmd.add_argument(
        "--patch-budget",
        type=int,
        default=DEFAULT_PATCH_BUDGET,
        help="Max visual patches per page (~720 => ~11.5 KB/page).",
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
    search_cmd.add_argument(
        "--model",
        default=None,
        help="Override query encoder model ID (defaults to index metadata).",
    )
    search_cmd.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cuda, mps, or cpu.",
    )
    search_cmd.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback port for --preview (0 picks a free ephemeral port).",
    )

    serve_cmd = subparsers.add_parser(
        "serve",
        help="Launch the local loopback visual heatmap preview UI.",
    )
    serve_cmd.add_argument("target", type=Path, help="Indexed PDF file or directory.")
    serve_cmd.add_argument("--port", type=int, default=8765, help="Loopback port (127.0.0.1).")
    serve_cmd.add_argument(
        "--model",
        default=None,
        help="Override query encoder model ID (defaults to index metadata).",
    )
    serve_cmd.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cuda, mps, or cpu.",
    )
    serve_cmd.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the system browser.",
    )

    info_cmd = subparsers.add_parser(
        "info",
        help="Inspect local .visgrep index stats and footprint.",
    )
    info_cmd.add_argument("target", type=Path, nargs="?", default=Path("."), help="Target path.")
    info_cmd.add_argument("--json", action="store_true", help="Emit JSON output.")

    mcp_cmd = subparsers.add_parser(
        "mcp",
        help="Run a local zero-dependency stdio MCP server for AI coding agents.",
    )
    mcp_cmd.add_argument(
        "target",
        type=Path,
        help="PDF/image file or directory with a .visgrep index.",
    )
    mcp_cmd.add_argument(
        "--model",
        default=None,
        help="Override query encoder model ID (defaults to index metadata).",
    )
    mcp_cmd.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cuda, mps, or cpu.",
    )

    gallery_cmd = subparsers.add_parser(
        "export-gallery",
        help="Export search hits and red-gold heatmaps as a static zero-backend HTML/PNG folder.",
    )
    gallery_cmd.add_argument("target", type=Path, help="Indexed PDF/image file or directory.")
    gallery_cmd.add_argument("query", help="Natural language visual query (EN / ZH).")
    gallery_cmd.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("visgrep-gallery"),
        help="Output directory for index.html, data.json, and assets/*.png.",
    )
    gallery_cmd.add_argument("-k", "--top-k", type=int, default=6, help="Number of hits to export.")
    gallery_cmd.add_argument("--title", default=None, help="Custom gallery HTML page title.")
    gallery_cmd.add_argument(
        "--opacity",
        type=float,
        default=0.72,
        help="Red-gold heatmap intensity (0.1-1.0).",
    )
    gallery_cmd.add_argument(
        "--max-side",
        type=int,
        default=1400,
        help="Maximum exported PNG width or height in pixels (256-3200).",
    )
    gallery_cmd.add_argument(
        "--padding",
        type=float,
        default=0.04,
        help="Relative margin around each cropped hot region (0.0-0.25).",
    )
    gallery_cmd.add_argument(
        "--model",
        default=None,
        help="Override query encoder model ID (defaults to index metadata).",
    )
    gallery_cmd.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cuda, mps, or cpu.",
    )
    gallery_cmd.add_argument("--json", action="store_true", help="Emit JSON export summary.")

    return parser


def _cmd_index(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    root, docs = discover_documents(args.target)
    encoder = VisualEncoder(
        model_id=args.model,
        patch_budget=args.patch_budget,
        device=args.device,
        batch_size=args.batch_size,
    )

    with BinaryIndexStore(root).open(create=True) as store:
        existing_meta = store.get_meta()
        existing_model = existing_meta.get("model_id", "")
        if existing_model and existing_model != args.model:
            # Model changed: drop stale binary vectors so all pages share one embedding space.
            for rel in list(store.indexed_files()):
                store.mark_file_deleted(rel)
            store.compact()

        store.set_meta(
            model_id=args.model,
            dim=encoder.dim,
            patch_budget=args.patch_budget,
        )
        plan = plan_incremental_changes(root, docs, store.indexed_files())

        if not plan.has_changes:
            stats = store.stats()
            print(
                f"[visgrep] Up to date: {stats.num_files} files, {stats.num_pages} pages "
                f"({_fmt_bytes(stats.binary_bytes)}, {_fmt_bytes(stats.bytes_per_page)}/page)."
            )
            return 0

        for rel in plan.deleted:
            store.mark_file_deleted(rel)

        encoded_pages_count = 0
        for entry in plan.to_index:
            rendered = list(render_document_pages(entry.abs_path, patch_budget=args.patch_budget))
            if not rendered:
                continue
            encoded = encoder.encode_images([p.image for p in rendered])
            packed_rows = [
                (r.page_num, e.grid_h, e.grid_w, pack_binary(e.embeddings))
                for r, e in zip(rendered, encoded, strict=True)
            ]
            encoded_pages_count += store.upsert_file_pages(
                entry.rel_path,
                entry.sha256,
                packed_rows,
            )

        reclaimed = 0
        if plan.deleted or plan.modified:
            reclaimed = store.compact()

        stats = store.stats()

    elapsed = time.perf_counter() - t0
    print(
        f"[visgrep] Indexed +{len(plan.added)} ~{len(plan.modified)} -{len(plan.deleted)} "
        f"({len(plan.unchanged)} unchanged) · {encoded_pages_count} pages encoded in {elapsed:.2f}s"
    )
    print(
        f"[visgrep] Runtime: {encoder.runtime.reason} (batch={encoder.runtime.batch_size}) · "
        f"Footprint: {_fmt_bytes(stats.binary_bytes)} ({_fmt_bytes(stats.bytes_per_page)}/page, "
        f"{stats.compression_ratio:.1f}x vs FP32)"
        + (f" · compacted {_fmt_bytes(reclaimed)}" if reclaimed else "")
    )
    return 0


def _print_hits_terminal(response, elapsed_s: float) -> None:
    color = _supports_color()
    c_file = "\033[1;36m" if color else ""
    c_page = "\033[1;33m" if color else ""
    c_score = "\033[32m" if color else ""
    c_dim = "\033[2m" if color else ""
    c_rst = "\033[0m" if color else ""

    if not response.hits:
        print("[visgrep] 0 matches (index is empty).")
        return

    max_loc = max(len(f"{h.page.rel_path}:p{h.page.page_num}") for h in response.hits)
    for hit in response.hits:
        loc_plain = f"{hit.page.rel_path}:p{hit.page.page_num}"
        pad = " " * (max_loc - len(loc_plain) + 2)
        print(
            f"{c_file}{hit.page.rel_path}{c_rst}:{c_page}p{hit.page.page_num}{c_rst}{pad}"
            f"{c_score}score={hit.score:>6.1f}{c_rst}  "
            f"{c_dim}[{elapsed_s:.2f}s]{c_rst}"
        )


def _cmd_search(args: argparse.Namespace) -> int:
    root = resolve_target_root(args.target)
    with BinaryIndexStore(root).open(create=False) as store:
        model_id = args.model or store.model_id or DEFAULT_MODEL_ID
        encoder = VisualEncoder(model_id=model_id, dim=store.dim, device=args.device)
        query_vecs = encoder.encode_query(args.query)
        response = search_index(store, query_vecs, top_k=args.top_k)

    if args.json:
        payload = serialize_search_response(args.query, model_id, response, include_grid=False)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_hits_terminal(response, response.elapsed_ms / 1000.0)

    if args.preview:
        preview_state = serialize_search_response(
            args.query,
            model_id,
            response,
            include_grid=True,
        )

        def live_search(new_query: str, k: int) -> dict:
            q_vecs = encoder.encode_query(new_query)
            with BinaryIndexStore(root).open(create=False) as st:
                res = search_index(st, q_vecs, top_k=k)
            return serialize_search_response(new_query, model_id, res, include_grid=True)

        server = PreviewServer(
            root,
            initial_state=preview_state,
            search_fn=live_search,
            port=args.port,
        )
        print(f"[visgrep] Heatmap preview: {server.url} (Ctrl+C to stop)")
        server.serve_forever(open_browser=True)

    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    root = resolve_target_root(args.target)
    with BinaryIndexStore(root).open(create=False) as store:
        stats = store.stats()
        model_id = args.model or store.model_id or DEFAULT_MODEL_ID
        dim = store.dim

    encoder = VisualEncoder(model_id=model_id, dim=dim, device=args.device)
    initial_state = {
        "query": "",
        "model_id": model_id,
        "total_pages": stats.num_pages,
        "elapsed_ms": 0.0,
        "hits": [],
    }

    def live_search(new_query: str, k: int) -> dict:
        q_vecs = encoder.encode_query(new_query)
        with BinaryIndexStore(root).open(create=False) as st:
            res = search_index(st, q_vecs, top_k=k)
        return serialize_search_response(new_query, model_id, res, include_grid=True)

    server = PreviewServer(
        root,
        initial_state=initial_state,
        search_fn=live_search,
        port=args.port,
    )
    print(
        f"[visgrep] Serving visual heatmap UI for {stats.num_pages} pages on {server.url} "
        f"(Ctrl+C to stop)"
    )
    server.serve_forever(open_browser=not args.no_browser)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    root = resolve_target_root(args.target)
    with BinaryIndexStore(root).open(create=False) as store:
        stats = store.stats()

    if args.json:
        print(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print(f"Index dir : {stats.index_dir}")
    print(f"Model     : {stats.model_id} (dim={stats.dim}, 1-bit)")
    print(
        f"Documents : {stats.num_files} files, {stats.num_pages} pages "
        f"({stats.total_patches} patches)"
    )
    print(
        f"Footprint : {_fmt_bytes(stats.binary_bytes)} binary "
        f"({_fmt_bytes(stats.bytes_per_page)}/page) + {_fmt_bytes(stats.sqlite_bytes)} sqlite"
    )
    print(
        f"Savings   : {stats.compression_ratio:.1f}x smaller than FP32 "
        f"({_fmt_bytes(stats.fp32_equivalent_bytes)})"
    )
    if stats.dead_bytes:
        print(f"Dead space: {_fmt_bytes(stats.dead_bytes)} (will compact on next update)")
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    if not args.target.exists():
        raise FileNotFoundError(f"Target path does not exist: {args.target}")
    root = resolve_target_root(args.target)
    return serve_mcp_stdio(root, model_id=args.model, device=args.device)


def _cmd_export_gallery(args: argparse.Namespace) -> int:
    root = resolve_target_root(args.target)
    with BinaryIndexStore(root).open(create=False) as store:
        model_id = args.model or store.model_id or DEFAULT_MODEL_ID
        encoder = VisualEncoder(model_id=model_id, dim=store.dim, device=args.device)
        query_vecs = encoder.encode_query(args.query)
        response = search_index(store, query_vecs, top_k=args.top_k)

    result = export_gallery(
        root,
        args.output,
        args.query,
        model_id,
        response,
        title=args.title,
        opacity=args.opacity,
        max_side=args.max_side,
        padding=args.padding,
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"[visgrep] Exported static gallery ({result.num_hits} hits / "
            f"{result.total_pages} pages) -> {result.index_html}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "index":
            return _cmd_index(args)
        if args.command == "search":
            return _cmd_search(args)
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "info":
            return _cmd_info(args)
        if args.command == "mcp":
            return _cmd_mcp(args)
        if args.command == "export-gallery":
            return _cmd_export_gallery(args)
    except (
        FileNotFoundError,
        PermissionError,
        ValueError,
        LicenseViolationError,
        ModelAccessError,
    ) as exc:
        print(f"[visgrep] Error: {exc}", file=sys.stderr)
        return 2

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
