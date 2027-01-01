"""Zero-dependency stdio JSON-RPC 2.0 MCP server for visgrep."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from visgrep import __version__
from visgrep.encoder import (
    DEFAULT_MODEL_ID,
    LicenseViolationError,
    ModelAccessError,
    VisualEncoder,
)
from visgrep.preview import (
    compose_red_gold_overlay,
    crop_evidence_region,
    extract_hot_regions,
    resolve_safe_dir,
    resolve_safe_document,
    serialize_search_response,
)
from visgrep.render import render_single_page
from visgrep.search import search_index
from visgrep.store import BinaryIndexStore

DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

TOOLS: list[dict[str, Any]] = [
    {
        "name": "visgrep_search",
        "description": (
            "Search indexed PDF pages and images visually with zero-OCR 1-bit Hamming MaxSim and "
            "return ranked hits with normalized red-gold hot-region bounding boxes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language visual query in English or Chinese.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of page hits to return (1-50).",
                    "default": 5,
                    "minimum": 1,
                    "maximum": 50,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "visgrep_info",
        "description": (
            "Inspect local .visgrep 1-bit binary index statistics, model ID, page count, "
            "storage footprint, and FP32 compression ratio."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "visgrep_render_page",
        "description": (
            "Render a single indexed PDF page or image as a base64 PNG image (MCP image content) "
            "for visual inspection of charts, diagrams, screenshots, or scanned clauses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {
                    "type": "string",
                    "description": "Relative PDF or image path under the index root.",
                },
                "page": {
                    "type": "integer",
                    "description": (
                        "1-based page number to render (always 1 for standalone images)."
                    ),
                    "minimum": 1,
                },
                "max_side": {
                    "type": "integer",
                    "description": "Maximum output image width or height in pixels.",
                    "default": 1200,
                    "minimum": 128,
                    "maximum": 2400,
                },
            },
            "required": ["file", "page"],
        },
    },
    {
        "name": "visgrep_crop_evidence",
        "description": (
            "Locate top-matching red-gold heatmap bounding boxes for a query, crop high-res "
            "local evidence PNGs (and optional heatmap overlays) to disk, and return their paths "
            "and normalized coordinates for fine chart inspection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language visual query in English or Chinese.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of top matched pages to crop (1-10).",
                    "default": 1,
                    "minimum": 1,
                    "maximum": 10,
                },
                "padding": {
                    "type": "number",
                    "description": (
                        "Relative margin expanded around each hot-region bbox (0.0-0.25)."
                    ),
                    "default": 0.04,
                    "minimum": 0.0,
                    "maximum": 0.25,
                },
                "max_side": {
                    "type": "integer",
                    "description": "Maximum source page dimension before cropping (256-3200).",
                    "default": 1800,
                    "minimum": 256,
                    "maximum": 3200,
                },
                "include_overlay": {
                    "type": "boolean",
                    "description": "Also save a full-page red-gold heatmap overlay PNG per hit.",
                    "default": False,
                },
                "output_dir": {
                    "type": "string",
                    "description": (
                        "Optional relative directory under index root (default .visgrep/crops)."
                    ),
                },
            },
            "required": ["query"],
        },
    },
]


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_text(payload: dict[str, Any] | str, *, is_error: bool = False) -> dict[str, Any]:
    text = (
        payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _require_int(args: dict[str, Any], key: str, default: int | None = None) -> int:
    raw = args.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Parameter {key!r} must be an integer.")
    return raw


def _require_float(args: dict[str, Any], key: str, default: float) -> float:
    raw = args.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Parameter {key!r} must be a number.")
    return float(raw)


def _require_bool(args: dict[str, Any], key: str, default: bool) -> bool:
    raw = args.get(key, default)
    if not isinstance(raw, bool):
        raise ValueError(f"Parameter {key!r} must be a boolean.")
    return raw


def _safe_stem(rel_path: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(rel_path).stem).strip("._-")
    return (cleaned or "doc")[:48]


class McpServer:
    """Lightweight JSON-RPC 2.0 MCP server backed by a local `.visgrep` index."""

    def __init__(
        self,
        root_dir: Path,
        *,
        model_id: str | None = None,
        device: str = "auto",
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.model_id_override = model_id
        self.device = device
        self._encoder: VisualEncoder | None = None
        self._encoder_key: tuple[str, int] | None = None

    def _get_encoder(self, model_id: str, dim: int) -> VisualEncoder:
        key = (model_id, dim)
        if self._encoder is None or self._encoder_key != key:
            self._encoder = VisualEncoder(model_id=model_id, dim=dim, device=self.device)
            self._encoder_key = key
        return self._encoder

    def _call_search(self, args: dict[str, Any]) -> dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Parameter 'query' must be a non-empty string.")
        top_k = _require_int(args, "top_k", default=5)
        if not (1 <= top_k <= 50):
            raise ValueError("Parameter 'top_k' must be between 1 and 50.")

        with BinaryIndexStore(self.root_dir).open(create=False) as store:
            model_id = self.model_id_override or store.model_id or DEFAULT_MODEL_ID
            dim = store.dim
            encoder = self._get_encoder(model_id, dim)
            query_vecs = encoder.encode_query(query.strip())
            response = search_index(store, query_vecs, top_k=top_k)

        payload = serialize_search_response(query.strip(), model_id, response, include_grid=False)
        return _tool_text(payload)

    def _call_info(self) -> dict[str, Any]:
        with BinaryIndexStore(self.root_dir).open(create=False) as store:
            stats = store.stats()
        return _tool_text(stats.to_dict())

    def _call_render_page(self, args: dict[str, Any]) -> dict[str, Any]:
        rel_file = args.get("file")
        if not isinstance(rel_file, str) or not rel_file.strip():
            raise ValueError("Parameter 'file' must be a non-empty relative document path.")
        page_num = _require_int(args, "page")
        if page_num < 1:
            raise ValueError("Parameter 'page' must be >= 1.")
        max_side = _require_int(args, "max_side", default=1200)
        if not (128 <= max_side <= 2400):
            raise ValueError("Parameter 'max_side' must be between 128 and 2400.")

        doc_path = resolve_safe_document(self.root_dir, rel_file)
        img = render_single_page(doc_path, page_num, max_side=max_side)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        meta = {"file": rel_file, "page": page_num, "width": img.width, "height": img.height}
        return {
            "content": [
                {"type": "image", "data": png_b64, "mimeType": "image/png"},
                {"type": "text", "text": json.dumps(meta, ensure_ascii=False)},
            ],
            "isError": False,
        }

    def _call_crop_evidence(self, args: dict[str, Any]) -> dict[str, Any]:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Parameter 'query' must be a non-empty string.")
        cleaned_query = query.strip()
        top_k = _require_int(args, "top_k", default=1)
        if not (1 <= top_k <= 10):
            raise ValueError("Parameter 'top_k' must be between 1 and 10.")
        padding = _require_float(args, "padding", default=0.04)
        if not (0.0 <= padding <= 0.25):
            raise ValueError("Parameter 'padding' must be between 0.0 and 0.25.")
        max_side = _require_int(args, "max_side", default=1800)
        if not (256 <= max_side <= 3200):
            raise ValueError("Parameter 'max_side' must be between 256 and 3200.")
        include_overlay = _require_bool(args, "include_overlay", default=False)
        raw_out_dir = args.get("output_dir")
        if raw_out_dir is None:
            out_dir = resolve_safe_dir(self.root_dir, ".visgrep/crops")
        elif isinstance(raw_out_dir, str) and raw_out_dir.strip():
            out_dir = resolve_safe_dir(self.root_dir, raw_out_dir.strip())
        else:
            raise ValueError("Parameter 'output_dir' must be a non-empty relative path.")

        with BinaryIndexStore(self.root_dir).open(create=False) as store:
            model_id = self.model_id_override or store.model_id or DEFAULT_MODEL_ID
            dim = store.dim
            encoder = self._get_encoder(model_id, dim)
            query_vecs = encoder.encode_query(cleaned_query)
            response = search_index(store, query_vecs, top_k=top_k)

        out_dir.mkdir(parents=True, exist_ok=True)
        full_page_bbox = {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}
        crops: list[dict[str, Any]] = []

        for rank, hit in enumerate(response.hits, start=1):
            doc_path = resolve_safe_document(self.root_dir, hit.page.rel_path)
            src_img = render_single_page(doc_path, hit.page.page_num, max_side=max_side)
            hot_regions = extract_hot_regions(hit.patch_scores)
            fallback = not bool(hot_regions)
            target_bbox = hot_regions[0] if hot_regions else full_page_bbox
            cropped_img, bbox_rel, bbox_px = crop_evidence_region(
                src_img,
                target_bbox,
                padding=padding,
            )

            sig = hashlib.sha256(
                f"{cleaned_query}|{hit.page.rel_path}|{hit.page.page_num}|{rank}|{padding}|{max_side}".encode()
            ).hexdigest()[:8]
            prefix = f"{_safe_stem(hit.page.rel_path)}_p{hit.page.page_num}_r{rank}_{sig}"
            crop_path = out_dir / f"{prefix}_crop.png"
            cropped_img.save(crop_path, format="PNG")

            entry: dict[str, Any] = {
                "rank": rank,
                "file": hit.page.rel_path,
                "page": hit.page.page_num,
                "score": round(hit.score, 3),
                "crop_path": str(crop_path),
                "width": cropped_img.width,
                "height": cropped_img.height,
                "source_width": src_img.width,
                "source_height": src_img.height,
                "bbox_rel": bbox_rel,
                "bbox_px": bbox_px,
                "raw_bbox_rel": {k: target_bbox[k] for k in ("x1", "y1", "x2", "y2")},
                "hot_score": round(float(hot_regions[0]["score"]), 3) if hot_regions else 0.0,
                "fallback_full_page": fallback,
            }
            if include_overlay:
                overlay_img = compose_red_gold_overlay(
                    src_img,
                    hit.patch_scores,
                    bbox=hot_regions[0] if hot_regions else None,
                )
                overlay_path = out_dir / f"{prefix}_overlay.png"
                overlay_img.save(overlay_path, format="PNG")
                entry["overlay_path"] = str(overlay_path)
            crops.append(entry)

        return _tool_text(
            {
                "query": cleaned_query,
                "model_id": model_id,
                "output_dir": str(out_dir),
                "elapsed_ms": round(response.elapsed_ms, 2),
                "crops": crops,
            }
        )

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "visgrep_search":
            return self._call_search(arguments)
        if name == "visgrep_info":
            return self._call_info()
        if name == "visgrep_render_page":
            return self._call_render_page(arguments)
        if name == "visgrep_crop_evidence":
            return self._call_crop_evidence(arguments)
        raise KeyError(name)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one parsed JSON-RPC 2.0 message; return None for notifications."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            req_id = message.get("id") if isinstance(message, dict) else None
            return _jsonrpc_error(req_id, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request.")

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _jsonrpc_error(message.get("id"), INVALID_REQUEST, "Missing method name.")

        # Notifications omit "id" and must never emit a response frame on stdio.
        if "id" not in message:
            return None

        req_id = message["id"]
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _jsonrpc_error(req_id, INVALID_PARAMS, "Params must be a JSON object.")

        if method == "initialize":
            requested = params.get("protocolVersion")
            version = (
                requested if requested in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "visgrep", "version": __version__},
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": TOOLS})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return _jsonrpc_error(
                    req_id, INVALID_PARAMS, "Expected string 'name' and object 'arguments'."
                )
            try:
                result = self._dispatch_tool(tool_name, arguments)
            except KeyError:
                return _jsonrpc_error(req_id, INVALID_PARAMS, f"Unknown tool: {tool_name}")
            except (
                FileNotFoundError,
                IndexError,
                PermissionError,
                ValueError,
                LicenseViolationError,
                ModelAccessError,
            ) as exc:
                return _jsonrpc_result(req_id, _tool_text(str(exc), is_error=True))
            except Exception as exc:
                return _jsonrpc_error(req_id, INTERNAL_ERROR, f"Tool execution failed: {exc}")
            return _jsonrpc_result(req_id, result)

        return _jsonrpc_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    def handle_line(self, raw_line: str) -> dict[str, Any] | None:
        """Decode and handle a single newline-delimited JSON-RPC frame."""
        stripped = raw_line.strip()
        if not stripped:
            return None
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return _jsonrpc_error(None, PARSE_ERROR, f"Parse error: {exc.msg}")
        return self.handle_message(payload)


def _write_frame(out: BinaryIO | TextIO, frame: dict[str, Any]) -> None:
    line = json.dumps(frame, ensure_ascii=False) + "\n"
    if isinstance(out, io.TextIOBase) or hasattr(out, "encoding"):
        out.write(line)  # type: ignore[arg-type]
    else:
        out.write(line.encode("utf-8"))  # type: ignore[arg-type]
    out.flush()


def serve_mcp_stdio(
    root_dir: Path,
    *,
    model_id: str | None = None,
    device: str = "auto",
    stdin: BinaryIO | TextIO | None = None,
    stdout: BinaryIO | TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP loop over stdio."""
    in_stream: BinaryIO | TextIO = (
        stdin if stdin is not None else getattr(sys.stdin, "buffer", sys.stdin)
    )
    out_stream: BinaryIO | TextIO = (
        stdout if stdout is not None else getattr(sys.stdout, "buffer", sys.stdout)
    )
    err_stream: TextIO = stderr if stderr is not None else sys.stderr
    server = McpServer(root_dir, model_id=model_id, device=device)

    for raw in in_stream:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
        # Redirect stdout to stderr during dispatch so ML libraries never corrupt MCP framing.
        with contextlib.redirect_stdout(err_stream):
            response = server.handle_line(line)
        if response is not None:
            _write_frame(out_stream, response)
    return 0
