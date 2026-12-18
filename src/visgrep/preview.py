"""Bilinear patch heatmap projection and zero-dependency loopback browser previewer."""

from __future__ import annotations

import io
import json
import threading
import webbrowser
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from visgrep.render import render_page_thumbnail, render_single_page
from visgrep.search import SearchResponse


def normalize_patch_scores(patch_scores: np.ndarray) -> np.ndarray:
    """Normalize a 2D patch score grid to `[0.0, 1.0]` float32.

    Constant grids map to all zeros rather than dividing by zero and emitting NaNs.
    """
    arr = np.asarray(patch_scores, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D patch_scores, got shape {arr.shape}")
    lo = float(arr.min())
    hi = float(arr.max())
    span = hi - lo
    if span <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / span, 0.0, 1.0).astype(np.float32)


def focus_patch_scores(
    patch_scores: np.ndarray,
    *,
    floor_percentile: float = 72.0,
    gamma: float = 1.6,
) -> np.ndarray:
    """Suppress page-background baseline noise and sharpen top-matching visual regions.

    Clamping values below `floor_percentile` to zero prevents uniform low-level haze
    across white page margins while preserving relative contrast on matched charts.
    """
    norm = normalize_patch_scores(patch_scores)
    if float(norm.max()) <= 0.0:
        return norm
    floor = float(np.percentile(norm, floor_percentile))
    if floor >= 1.0 - 1e-6:
        # Degenerate peak plateau (e.g. tiny grid where >28% of cells hit max): keep raw norm.
        return np.power(norm, gamma).astype(np.float32)
    shifted = np.clip((norm - floor) / (1.0 - floor), 0.0, 1.0)
    return np.power(shifted, gamma).astype(np.float32)


def project_patch_heatmap(
    patch_scores: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """Upsample a `(grid_h, grid_w)` score grid onto `(target_height, target_width)`.

    Uses pixel-center bilinear mapping clamped at grid borders so 1x1, 1xN, and Nx1
    grids project cleanly without out-of-bounds reads or edge artifacts.
    """
    if target_width < 1 or target_height < 1:
        raise ValueError(f"Target size must be positive, got ({target_width}, {target_height})")
    norm = normalize_patch_scores(patch_scores)
    grid_h, grid_w = norm.shape

    y_coords = (np.arange(target_height, dtype=np.float32) + 0.5) * (
        grid_h / float(target_height)
    ) - 0.5
    x_coords = (np.arange(target_width, dtype=np.float32) + 0.5) * (
        grid_w / float(target_width)
    ) - 0.5
    y_coords = np.clip(y_coords, 0.0, float(grid_h - 1))
    x_coords = np.clip(x_coords, 0.0, float(grid_w - 1))

    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, grid_h - 1)
    x1 = np.minimum(x0 + 1, grid_w - 1)
    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]

    top = (1.0 - wx) * norm[y0[:, None], x0[None, :]] + wx * norm[y0[:, None], x1[None, :]]
    bottom = (1.0 - wx) * norm[y1[:, None], x0[None, :]] + wx * norm[y1[:, None], x1[None, :]]
    out = (1.0 - wy) * top + wy * bottom
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def extract_hot_regions(
    patch_scores: np.ndarray,
    *,
    threshold: float = 0.55,
    top_n: int = 3,
) -> list[dict[str, float]]:
    """Extract top normalized bounding boxes `[0, 1]` around high-scoring patch clusters."""
    focused = focus_patch_scores(patch_scores)
    raw = np.asarray(patch_scores, dtype=np.float32)
    grid_h, grid_w = focused.shape
    if float(focused.max()) <= 0.0:
        return []

    hot_mask = focused >= threshold
    visited = np.zeros_like(hot_mask, dtype=bool)
    regions: list[dict[str, float]] = []

    for r in range(grid_h):
        for c in range(grid_w):
            if not hot_mask[r, c] or visited[r, c]:
                continue
            queue: deque[tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            r_min = r_max = r
            c_min = c_max = c
            peak = float(raw[r, c])
            mass = float(focused[r, c])

            while queue:
                cr, cc = queue.popleft()
                r_min = min(r_min, cr)
                r_max = max(r_max, cr)
                c_min = min(c_min, cc)
                c_max = max(c_max, cc)
                peak = max(peak, float(raw[cr, cc]))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if (
                        0 <= nr < grid_h
                        and 0 <= nc < grid_w
                        and hot_mask[nr, nc]
                        and not visited[nr, nc]
                    ):
                        visited[nr, nc] = True
                        mass += float(focused[nr, nc])
                        queue.append((nr, nc))

            regions.append(
                {
                    "x1": round(c_min / grid_w, 4),
                    "y1": round(r_min / grid_h, 4),
                    "x2": round((c_max + 1) / grid_w, 4),
                    "y2": round((r_max + 1) / grid_h, 4),
                    "score": round(peak, 3),
                    "_rank": mass * peak,
                }
            )

    regions.sort(key=lambda item: (-item["_rank"], -item["score"]))
    return [{k: v for k, v in reg.items() if k != "_rank"} for reg in regions[:top_n]]


def serialize_search_response(
    query: str,
    model_id: str,
    response: SearchResponse,
    *,
    include_grid: bool = False,
) -> dict[str, Any]:
    """Convert a `SearchResponse` into a JSON-safe payload for CLI `--json` and Web UI."""
    hits_payload: list[dict[str, Any]] = []
    for hit in response.hits:
        item: dict[str, Any] = {
            "file": hit.page.rel_path,
            "page": hit.page.page_num,
            "score": round(hit.score, 3),
            "grid_h": hit.page.grid_h,
            "grid_w": hit.page.grid_w,
            "hot_regions": extract_hot_regions(hit.patch_scores),
        }
        if include_grid:
            focused = focus_patch_scores(hit.patch_scores)
            item["patch_scores"] = np.round(focused, 3).tolist()
        hits_payload.append(item)

    return {
        "query": query,
        "model_id": model_id,
        "total_pages": response.total_pages,
        "elapsed_ms": round(response.elapsed_ms, 2),
        "hits": hits_payload,
    }


def resolve_safe_pdf(root_dir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly under `root_dir`, rejecting traversal outside the root."""
    root_resolved = root_dir.resolve()
    candidate = (root_resolved / rel_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise PermissionError(f"Path escapes index root: {rel_path}") from exc
    if not candidate.is_file() or candidate.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"PDF not found under index root: {rel_path}")
    return candidate


def load_preview_html() -> bytes:
    """Load the self-contained single-file preview HTML template from package resources."""
    return resources.files("visgrep").joinpath("preview_ui.html").read_bytes()


class PreviewServer:
    """Zero-dependency `127.0.0.1` loopback HTTP server for red-gold heatmap preview."""

    def __init__(
        self,
        root_dir: Path,
        *,
        initial_state: dict[str, Any],
        search_fn: Callable[[str, int], dict[str, Any]] | None = None,
        port: int = 0,
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.search_fn = search_fn
        self._state = dict(initial_state)
        self._state["searchable"] = search_fn is not None
        self._html_bytes = load_preview_html()
        self._lock = threading.Lock()
        self._httpd = self._build_server(port)
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def _build_server(self, port: int) -> ThreadingHTTPServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                content_type: str,
                cache_control: str = "no-store",
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache_control)
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(status, raw, "application/json; charset=utf-8")

            def _serve_rendered_png(self, query_str: str, *, thumbnail: bool) -> None:
                qs = parse_qs(query_str)
                rel_file = (qs.get("file") or [""])[0]
                page_raw = (qs.get("page") or ["1"])[0]
                try:
                    page_num = int(page_raw)
                    pdf_path = resolve_safe_pdf(parent.root_dir, rel_file)
                    img = (
                        render_page_thumbnail(pdf_path, page_num)
                        if thumbnail
                        else render_single_page(pdf_path, page_num)
                    )
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                    return
                except (FileNotFoundError, IndexError, ValueError) as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return

                buf = io.BytesIO()
                img.save(buf, format="PNG")
                self._send_bytes(
                    HTTPStatus.OK,
                    buf.getvalue(),
                    "image/png",
                    cache_control="private, max-age=600",
                )

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path in ("/", "/index.html"):
                    self._send_bytes(
                        HTTPStatus.OK,
                        parent._html_bytes,
                        "text/html; charset=utf-8",
                    )
                    return

                if parsed.path == "/api/state":
                    with parent._lock:
                        payload = dict(parent._state)
                    self._send_json(HTTPStatus.OK, payload)
                    return

                if parsed.path == "/api/search":
                    if parent.search_fn is None:
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "Interactive search is not enabled in static preview mode."},
                        )
                        return
                    qs = parse_qs(parsed.query)
                    q = (qs.get("q") or [""])[0].strip()
                    k = max(1, min(50, int((qs.get("k") or ["5"])[0])))
                    if not q:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty query"})
                        return
                    result = parent.search_fn(q, k)
                    result["searchable"] = True
                    with parent._lock:
                        parent._state = dict(result)
                    self._send_json(HTTPStatus.OK, result)
                    return

                if parsed.path == "/api/page":
                    self._serve_rendered_png(parsed.query, thumbnail=False)
                    return

                if parsed.path == "/api/thumb":
                    self._serve_rendered_png(parsed.query, thumbnail=True)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        return ThreadingHTTPServer(("127.0.0.1", port), Handler)

    def start_background(self) -> str:
        """Start serving in a daemon thread (used by tests and embedded callers)."""
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def serve_forever(self, open_browser: bool = True) -> None:
        """Serve on `127.0.0.1` until Ctrl+C."""
        if open_browser:
            webbrowser.open(self.url)
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
