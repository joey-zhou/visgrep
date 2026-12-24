"""Zero-dependency stdio JSON-RPC 2.0 MCP server for visgrep."""

from __future__ import annotations

import base64
import contextlib
import io
import json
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
from visgrep.preview import resolve_safe_pdf, serialize_search_response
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
            "Search indexed PDF pages visually with zero-OCR 1-bit Hamming MaxSim and "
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
            "Render a single indexed PDF page as a base64 PNG image (MCP image content) "
            "for visual inspection of charts, diagrams, or scanned clauses."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file": {
                    "type": "string",
                    "description": "Relative PDF path under the index root from visgrep_search.",
                },
                "page": {
                    "type": "integer",
                    "description": "1-based page number to render.",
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
            raise ValueError("Parameter 'file' must be a non-empty relative PDF path.")
        page_num = _require_int(args, "page")
        if page_num < 1:
            raise ValueError("Parameter 'page' must be >= 1.")
        max_side = _require_int(args, "max_side", default=1200)
        if not (128 <= max_side <= 2400):
            raise ValueError("Parameter 'max_side' must be between 128 and 2400.")

        pdf_path = resolve_safe_pdf(self.root_dir, rel_file)
        img = render_single_page(pdf_path, page_num, max_side=max_side)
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

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "visgrep_search":
            return self._call_search(arguments)
        if name == "visgrep_info":
            return self._call_info()
        if name == "visgrep_render_page":
            return self._call_render_page(arguments)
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
