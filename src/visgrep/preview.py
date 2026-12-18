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
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from visgrep.render import render_single_page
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
    threshold: float = 0.75,
    top_n: int = 3,
) -> list[dict[str, float]]:
    """Extract top normalized bounding boxes `[0, 1]` around high-scoring patch clusters."""
    norm = normalize_patch_scores(patch_scores)
    raw = np.asarray(patch_scores, dtype=np.float32)
    grid_h, grid_w = norm.shape
    if float(norm.max()) <= 0.0:
        return []

    hot_mask = norm >= threshold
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
                        queue.append((nr, nc))

            regions.append(
                {
                    "x1": round(c_min / grid_w, 4),
                    "y1": round(r_min / grid_h, 4),
                    "x2": round((c_max + 1) / grid_w, 4),
                    "y2": round((r_max + 1) / grid_h, 4),
                    "score": round(peak, 3),
                }
            )

    regions.sort(key=lambda item: -item["score"])
    return regions[:top_n]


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
            norm = normalize_patch_scores(hit.patch_scores)
            item["patch_scores"] = np.round(norm, 3).tolist()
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


_PREVIEW_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>visgrep — Visual Heatmap Preview</title>
<style>
  :root {
    --bg: #0c0d10;
    --panel: #14161c;
    --border: #252834;
    --text: #eceef4;
    --muted: #8b91a5;
    --accent: #f59e0b;
    --hot: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .brand {
    font-weight: 700;
    letter-spacing: 0.4px;
    color: var(--accent);
    white-space: nowrap;
  }
  .search-form {
    display: flex;
    flex: 1;
    gap: 8px;
    max-width: 680px;
  }
  .search-form input {
    flex: 1;
    background: #0d0f14;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 14px;
  }
  .search-form button, .toggle-btn {
    background: #1f2430;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 12px;
    font-size: 13px;
    cursor: pointer;
  }
  .search-form button:hover, .toggle-btn:hover { border-color: var(--accent); }
  .toggle-btn.active { background: #3b240b; border-color: var(--accent); color: #fde68a; }
  .controls {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-left: auto;
    font-size: 12px;
    color: var(--muted);
  }
  .controls input[type="range"] { width: 100px; accent-color: var(--accent); }
  main {
    display: flex;
    flex: 1;
    min-height: 0;
  }
  aside {
    width: 310px;
    border-right: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    flex-direction: column;
    overflow-y: auto;
  }
  .meta-bar {
    padding: 10px 14px;
    font-size: 12px;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
  }
  .hit-card {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    transition: background 0.12s;
  }
  .hit-card:hover { background: #1a1e28; }
  .hit-card.selected {
    background: #231c15;
    border-left: 3px solid var(--accent);
  }
  .hit-file {
    font-size: 13px;
    font-weight: 600;
    word-break: break-all;
  }
  .hit-sub {
    margin-top: 4px;
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: var(--muted);
  }
  .score-pill {
    color: #fbbf24;
    font-variant-numeric: tabular-nums;
    font-weight: 600;
  }
  .stage {
    flex: 1;
    overflow: auto;
    display: flex;
    align-items: flex-start;
    justify-content: center;
    padding: 20px;
    background: radial-gradient(circle at top, #171923, #0b0c10 70%);
  }
  .canvas-wrap {
    position: relative;
    display: inline-block;
    box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55);
    border: 1px solid var(--border);
    background: #ffffff;
  }
  .canvas-wrap canvas { display: block; max-width: 100%; height: auto; }
  #heatCanvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }
  .empty {
    color: var(--muted);
    padding: 32px;
    text-align: center;
    font-size: 14px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">visgrep</div>
  <form class="search-form" id="searchForm">
    <input id="queryInput" type="text" placeholder="Visual query (EN / ZH)..." />
    <button type="submit" id="searchBtn">Search</button>
  </form>
  <div class="controls">
    <button type="button" class="toggle-btn active" id="toggleHeat">Heatmap ON</button>
    <label>Opacity <input id="opacitySlider" type="range" min="0" max="100" value="65" /></label>
  </div>
</header>
<main>
  <aside>
    <div class="meta-bar" id="metaBar">Loading index state...</div>
    <div id="hitList"></div>
  </aside>
  <section class="stage">
    <div class="canvas-wrap" id="canvasWrap" style="display:none;">
      <canvas id="pageCanvas"></canvas>
      <canvas id="heatCanvas"></canvas>
    </div>
    <div class="empty" id="emptyState">Select a matched page or enter a query.</div>
  </section>
</main>
<script>
let state = { query: "", hits: [], total_pages: 0, elapsed_ms: 0, searchable: false };
let selectedIndex = 0;
let showHeat = true;
let heatOpacity = 0.65;

const queryInput = document.getElementById("queryInput");
const searchBtn = document.getElementById("searchBtn");
const metaBar = document.getElementById("metaBar");
const hitList = document.getElementById("hitList");
const canvasWrap = document.getElementById("canvasWrap");
const emptyState = document.getElementById("emptyState");
const pageCanvas = document.getElementById("pageCanvas");
const heatCanvas = document.getElementById("heatCanvas");
const toggleHeatBtn = document.getElementById("toggleHeat");
const opacitySlider = document.getElementById("opacitySlider");

// Red-Gold heatmap palette: transparent below 0.22 -> deep crimson -> orange -> bright gold.
function redGoldColor(v) {
  if (v < 0.22) return [0, 0, 0, 0];
  const t = Math.min(1, (v - 0.22) / 0.78);
  let r, g, b;
  if (t < 0.45) {
    const k = t / 0.45;
    r = Math.round(145 + 100 * k);
    g = Math.round(18 + 52 * k);
    b = Math.round(18 + 8 * k);
  } else if (t < 0.8) {
    const k = (t - 0.45) / 0.35;
    r = 250;
    g = Math.round(70 + 115 * k);
    b = Math.round(26 * (1 - k));
  } else {
    const k = (t - 0.8) / 0.2;
    r = 255;
    g = Math.round(185 + 62 * k);
    b = Math.round(10 + 130 * k);
  }
  const alpha = Math.round(255 * Math.pow(t, 0.85) * heatOpacity);
  return [r, g, b, alpha];
}

function drawHeatmap(grid) {
  const ctx = heatCanvas.getContext("2d");
  ctx.clearRect(0, 0, heatCanvas.width, heatCanvas.height);
  if (!showHeat || !grid || !grid.length) return;
  const gh = grid.length;
  const gw = grid[0].length;

  // Render colored patch grid onto an offscreen canvas, then bilinearly upscale cleanly.
  const off = document.createElement("canvas");
  off.width = gw;
  off.height = gh;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(gw, gh);
  const d = imgData.data;
  let ptr = 0;
  for (let r = 0; r < gh; r++) {
    for (let c = 0; c < gw; c++) {
      const [R, G, B, A] = redGoldColor(grid[r][c]);
      d[ptr++] = R; d[ptr++] = G; d[ptr++] = B; d[ptr++] = A;
    }
  }
  octx.putImageData(imgData, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, heatCanvas.width, heatCanvas.height);
}

function renderSelectedHit() {
  const hit = state.hits[selectedIndex];
  if (!hit) {
    canvasWrap.style.display = "none";
    emptyState.style.display = "block";
    return;
  }
  emptyState.style.display = "none";
  canvasWrap.style.display = "inline-block";

  const img = new Image();
  img.onload = () => {
    pageCanvas.width = img.naturalWidth;
    pageCanvas.height = img.naturalHeight;
    heatCanvas.width = img.naturalWidth;
    heatCanvas.height = img.naturalHeight;
    pageCanvas.getContext("2d").drawImage(img, 0, 0);
    drawHeatmap(hit.patch_scores);
  };
  img.src = `/api/page?file=${encodeURIComponent(hit.file)}&page=${hit.page}`;
}

function renderList() {
  queryInput.value = state.query || "";
  searchBtn.disabled = !state.searchable;
  queryInput.disabled = !state.searchable;
  const hitSummary = `${state.hits.length} hits / ${state.total_pages} pages`;
  metaBar.textContent = `${hitSummary} · ${state.elapsed_ms} ms`;
  hitList.innerHTML = "";
  state.hits.forEach((hit, idx) => {
    const card = document.createElement("div");
    card.className = "hit-card" + (idx === selectedIndex ? " selected" : "");
    card.innerHTML = `
      <div class="hit-file">${hit.file}</div>
      <div class="hit-sub">
        <span>Page ${hit.page} (${hit.grid_w}×${hit.grid_h})</span>
        <span class="score-pill">${hit.score.toFixed(1)}</span>
      </div>`;
    card.onclick = () => {
      selectedIndex = idx;
      renderList();
      renderSelectedHit();
    };
    hitList.appendChild(card);
  });
}

toggleHeatBtn.onclick = () => {
  showHeat = !showHeat;
  toggleHeatBtn.classList.toggle("active", showHeat);
  toggleHeatBtn.textContent = showHeat ? "Heatmap ON" : "Heatmap OFF";
  const hit = state.hits[selectedIndex];
  if (hit) drawHeatmap(hit.patch_scores);
};

opacitySlider.oninput = (e) => {
  heatOpacity = Number(e.target.value) / 100;
  const hit = state.hits[selectedIndex];
  if (hit) drawHeatmap(hit.patch_scores);
};

document.getElementById("searchForm").onsubmit = async (e) => {
  e.preventDefault();
  if (!state.searchable) return;
  const q = queryInput.value.trim();
  if (!q) return;
  metaBar.textContent = "Searching...";
  const res = await fetch(`/api/search?q=${encodeURIComponent(q)}&k=8`);
  if (res.ok) {
    state = await res.json();
    selectedIndex = 0;
    renderList();
    renderSelectedHit();
  }
};

fetch("/api/state").then(r => r.json()).then(data => {
  state = data;
  selectedIndex = 0;
  renderList();
  renderSelectedHit();
});
</script>
</body>
</html>
"""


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

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path in ("/", "/index.html"):
                    self._send_bytes(
                        HTTPStatus.OK,
                        _PREVIEW_HTML.encode("utf-8"),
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
                    qs = parse_qs(parsed.query)
                    rel_file = (qs.get("file") or [""])[0]
                    page_raw = (qs.get("page") or ["1"])[0]
                    try:
                        page_num = int(page_raw)
                        pdf_path = resolve_safe_pdf(parent.root_dir, rel_file)
                        img = render_single_page(pdf_path, page_num)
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
                        cache_control="private, max-age=300",
                    )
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
