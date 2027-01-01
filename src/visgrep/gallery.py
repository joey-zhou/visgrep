"""Standalone zero-backend static HTML + PNG gallery exporter for visgrep."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from visgrep.preview import (
    compose_red_gold_overlay,
    crop_evidence_region,
    extract_hot_regions,
    resolve_safe_document,
)
from visgrep.render import render_single_page
from visgrep.search import SearchResponse

_FULL_PAGE_BBOX = {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}


@dataclass(frozen=True)
class ExportResult:
    """Summary of an exported static gallery folder."""

    output_dir: Path
    index_html: Path
    data_json: Path
    num_hits: int
    total_pages: int
    query: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "index_html": str(self.index_html),
            "data_json": str(self.data_json),
            "num_hits": self.num_hits,
            "total_pages": self.total_pages,
            "query": self.query,
        }


def _short_model(model_id: str) -> str:
    parts = [p for p in model_id.replace("\\", "/").split("/") if p]
    return "/".join(parts[-2:]) if len(parts) >= 2 else (parts[0] if parts else model_id)


def _render_gallery_html(title: str, payload: dict[str, Any]) -> str:
    # Escape closing script tags so arbitrary filenames or queries cannot break inline JSON.
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    safe_title = html.escape(title, quote=True)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #090a0d; --surface: #111318; --surface-2: #171a22;
    --border: rgba(255,255,255,0.08); --border-strong: rgba(255,255,255,0.14);
    --text: #f3f4f6; --text-2: #a1a8b8; --text-3: #6b7280;
    --amber: #f59e0b; --amber-soft: rgba(245,158,11,0.14);
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; height: 100%; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", "PingFang SC", sans-serif;
    overflow: hidden;
  }}
  body {{ display: flex; flex-direction: column; }}
  header {{
    height: 58px; padding: 0 18px; display: flex; align-items: center; gap: 14px;
    background: rgba(17,19,24,0.94); border-bottom: 1px solid var(--border); flex-shrink: 0;
  }}
  .brand {{ display: flex; align-items: center; gap: 9px; flex-shrink: 0; }}
  .brand-mark {{
    width: 28px; height: 28px; border-radius: 8px; display: grid; place-items: center;
    background: linear-gradient(135deg, #f59e0b 0%, #ea580c 55%, #dc2626 100%);
  }}
  .brand-name {{ font-size: 15px; font-weight: 700; letter-spacing: -0.02em; }}
  .pill {{
    font-size: 10px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 2px 7px; border-radius: 999px; background: var(--amber-soft);
    color: #fbbf24; border: 1px solid rgba(245,158,11,0.28);
  }}
  .query-box {{
    flex: 1; min-width: 0; padding: 7px 12px; border-radius: 8px;
    background: #0b0d12; border: 1px solid var(--border-strong);
    font-size: 13px; color: var(--text); white-space: nowrap; overflow: hidden;
    text-overflow: ellipsis;
  }}
  .query-box span {{ color: var(--text-3); margin-right: 6px; }}
  .segmented {{
    display: inline-flex; padding: 3px; background: #0b0d12;
    border: 1px solid var(--border); border-radius: 9px; gap: 2px; flex-shrink: 0;
  }}
  .seg-btn {{
    border: none; background: transparent; color: var(--text-2); font-size: 12px;
    font-weight: 500; padding: 5px 11px; border-radius: 6px; cursor: pointer;
  }}
  .seg-btn:hover {{ color: var(--text); }}
  .seg-btn.active {{
    background: var(--surface-2); color: #fde68a;
    box-shadow: inset 0 0 0 1px rgba(245,158,11,0.34);
  }}
  main {{ display: flex; flex: 1; min-height: 0; }}
  aside {{
    width: 320px; flex-shrink: 0; background: var(--surface);
    border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0;
  }}
  .aside-head {{
    padding: 12px 16px; border-bottom: 1px solid var(--border);
    font-size: 12px; color: var(--text-2); display: flex; flex-direction: column; gap: 5px;
  }}
  .stat-row {{ display: flex; justify-content: space-between; align-items: center; }}
  .latency {{
    font-size: 11px; font-weight: 600; color: #34d399; padding: 1px 7px; border-radius: 999px;
    background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.25);
  }}
  .model-row {{
    font-size: 11px; color: var(--text-3); overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap;
  }}
  .hit-list {{
    flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 8px;
  }}
  .hit-card {{
    display: flex; gap: 11px; padding: 9px; border-radius: 10px; cursor: pointer;
    background: rgba(255,255,255,0.02); border: 1px solid transparent;
  }}
  .hit-card:hover {{ background: #1c202a; border-color: var(--border); }}
  .hit-card.selected {{
    background: linear-gradient(135deg, rgba(245,158,11,0.11), rgba(239,68,68,0.05));
    border-color: rgba(245,158,11,0.42);
  }}
  .thumb-wrap {{
    position: relative; width: 58px; height: 76px; border-radius: 6px; overflow: hidden;
    background: #1d212b; border: 1px solid rgba(255,255,255,0.1); flex-shrink: 0;
  }}
  .thumb-wrap img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
  .rank {{
    position: absolute; top: 4px; left: 4px; font-size: 10px; font-weight: 700;
    padding: 1px 5px; border-radius: 4px; background: rgba(9,10,13,0.84); color: var(--text);
  }}
  .hit-card.selected .rank {{ background: #f59e0b; color: #090a0d; }}
  .hit-body {{
    flex: 1; min-width: 0; display: flex; flex-direction: column; justify-content: space-between;
  }}
  .hit-title {{
    font-size: 12.5px; font-weight: 600; white-space: nowrap; overflow: hidden;
    text-overflow: ellipsis;
  }}
  .hit-meta {{
    display: flex; justify-content: space-between; font-size: 11.5px;
    color: var(--text-2); margin-top: 4px;
  }}
  .score {{ color: #fbbf24; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .bar {{
    height: 4px; border-radius: 999px; background: rgba(255,255,255,0.07);
    overflow: hidden; margin-top: 8px;
  }}
  .bar-fill {{
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #dc2626, #f59e0b, #fde047);
  }}
  .aside-foot {{
    padding: 9px 14px; border-top: 1px solid var(--border); font-size: 11px;
    color: var(--text-3); display: flex; justify-content: space-between;
  }}
  .stage {{
    flex: 1; min-width: 0; display: flex; flex-direction: column;
    background-image:
      radial-gradient(circle at 50% 0%, rgba(245,158,11,0.07), transparent 55%),
      radial-gradient(rgba(255,255,255,0.045) 1px, transparent 1px);
    background-size: 100% 100%, 22px 22px;
  }}
  .stage-bar {{
    height: 40px; padding: 0 22px; display: flex; align-items: center;
    justify-content: space-between; font-size: 12px; color: var(--text-2);
    border-bottom: 1px solid rgba(255,255,255,0.04); flex-shrink: 0;
  }}
  .stage-file {{
    display: flex; align-items: center; gap: 8px; color: var(--text); font-weight: 500;
  }}
  .dot {{
    width: 7px; height: 7px; border-radius: 50%; background: var(--amber);
    box-shadow: 0 0 8px var(--amber);
  }}
  .viewport {{
    flex: 1; min-height: 0; overflow: auto; display: flex; align-items: center;
    justify-content: center; padding: 20px;
  }}
  .frame {{
    position: relative; display: inline-block; max-width: 100%; max-height: 100%;
    border-radius: 8px; overflow: hidden; background: #fff;
    box-shadow: 0 22px 60px rgba(0,0,0,0.68), 0 0 0 1px rgba(255,255,255,0.14);
  }}
  .frame img {{
    display: block; max-width: calc(100vw - 380px); max-height: calc(100vh - 150px);
    width: auto; height: auto; user-select: none;
  }}
  #heatImg {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: fill; }}
  .split-handle {{
    position: absolute; top: 0; bottom: 0; width: 2px; background: #fbbf24;
    box-shadow: 0 0 12px rgba(245,158,11,0.85); cursor: ew-resize; display: none; z-index: 5;
  }}
  .split-knob {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%);
    width: 28px; height: 28px; border-radius: 50%; background: #111318;
    border: 2px solid #fbbf24; color: #fde68a; display: grid; place-items: center;
    font-size: 11px; font-weight: 700;
  }}
  .empty {{ text-align: center; color: var(--text-2); font-size: 14px; }}
  @media (max-width: 820px) {{
    html, body {{ overflow: auto; }}
    main {{ flex-direction: column; }}
    aside {{
      width: 100%; max-height: 36vh; border-right: none; border-bottom: 1px solid var(--border);
    }}
    .frame img {{ max-width: 94vw; max-height: 62vh; }}
    .query-box {{ display: none; }}
  }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-mark" aria-hidden="true">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none"
           stroke="#090a0d" stroke-width="2.5">
        <circle cx="11" cy="11" r="7"></circle>
        <line x1="20" y1="20" x2="16.2" y2="16.2"></line>
      </svg>
    </div>
    <span class="brand-name">visgrep</span>
    <span class="pill">Static Gallery</span>
  </div>
  <div class="query-box" id="queryBox"></div>
  <div class="segmented" role="group" aria-label="View Mode">
    <button type="button" class="seg-btn active" data-mode="heatmap">Heatmap</button>
    <button type="button" class="seg-btn" data-mode="split">Split</button>
    <button type="button" class="seg-btn" data-mode="original">Original</button>
    <button type="button" class="seg-btn" data-mode="crop">Crop</button>
  </div>
</header>
<main>
  <aside>
    <div class="aside-head">
      <div class="stat-row">
        <span id="metaSummary"></span>
        <span class="latency" id="latencyPill"></span>
      </div>
      <div class="model-row" id="modelRow"></div>
    </div>
    <div class="hit-list" id="hitList"></div>
    <div class="aside-foot">
      <span>↑ / ↓ Navigate</span>
      <span>H Heat · S Split · C Crop</span>
    </div>
  </aside>
  <section class="stage">
    <div class="stage-bar" id="stageBar" style="display:none;">
      <div class="stage-file"><span class="dot"></span><span id="activeFile"></span></div>
      <div id="activeMetrics"></div>
    </div>
    <div class="viewport">
      <div class="frame" id="frame" style="display:none;">
        <img id="baseImg" alt="Matched page" />
        <img id="heatImg" alt="Red-gold heatmap overlay" />
        <div class="split-handle" id="splitHandle"><div class="split-knob">⇄</div></div>
      </div>
      <div class="empty" id="emptyState" style="display:none;">No matching pages exported.</div>
    </div>
  </section>
</main>
<script id="gallery-data" type="application/json">{safe_json}</script>
<script>
const data = JSON.parse(document.getElementById("gallery-data").textContent);
let selected = 0;
let mode = "heatmap";
let splitRatio = 0.5;

const esc = s => String(s).replace(/[&<>"']/g, ch => (
  {{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[ch]
));

const queryBox = document.getElementById("queryBox");
queryBox.innerHTML = `<span>Query:</span>${{esc(data.query)}}`;
document.getElementById("metaSummary").textContent =
  `${{data.hits.length}} hits · ${{data.total_pages}} pages indexed`;
document.getElementById("latencyPill").textContent = `${{data.elapsed_ms}} ms`;
document.getElementById("modelRow").textContent =
  `Model: ${{data.model_short}} · 1-bit Hamming`;

const hitList = document.getElementById("hitList");
const stageBar = document.getElementById("stageBar");
const activeFile = document.getElementById("activeFile");
const activeMetrics = document.getElementById("activeMetrics");
const frame = document.getElementById("frame");
const baseImg = document.getElementById("baseImg");
const heatImg = document.getElementById("heatImg");
const splitHandle = document.getElementById("splitHandle");
const emptyState = document.getElementById("emptyState");
const modeButtons = document.querySelectorAll(".seg-btn");

function applyMode() {{
  const hit = data.hits[selected];
  if (!hit) return;
  if (mode === "crop") {{
    baseImg.src = hit.crop_image;
    heatImg.style.display = "none";
    splitHandle.style.display = "none";
    return;
  }}
  baseImg.src = hit.original_image;
  heatImg.src = hit.heatmap_image;
  if (mode === "original") {{
    heatImg.style.display = "none";
    splitHandle.style.display = "none";
  }} else if (mode === "split") {{
    const pct = Math.round(splitRatio * 100);
    heatImg.style.display = "block";
    heatImg.style.clipPath = `inset(0 0 0 ${{pct}}%)`;
    splitHandle.style.display = "block";
    splitHandle.style.left = pct + "%";
  }} else {{
    heatImg.style.display = "block";
    heatImg.style.clipPath = "none";
    splitHandle.style.display = "none";
  }}
}}

function renderList() {{
  hitList.innerHTML = "";
  const maxS = data.hits.length ? Math.max(...data.hits.map(h => h.score), 1) : 1;
  const minS = data.hits.length ? Math.min(...data.hits.map(h => h.score), 0) : 0;
  const span = Math.max(maxS - minS, 1);
  data.hits.forEach((hit, idx) => {{
    const pct = data.hits.length === 1 ? 100 : Math.round(35 + 65 * ((hit.score - minS) / span));
    const card = document.createElement("div");
    card.className = "hit-card" + (idx === selected ? " selected" : "");
    card.innerHTML = `
      <div class="thumb-wrap">
        <img src="${{esc(hit.heatmap_image)}}" alt="#${{hit.rank}}" loading="lazy" />
        <span class="rank">#${{hit.rank}}</span>
      </div>
      <div class="hit-body">
        <div>
          <div class="hit-title" title="${{esc(hit.file)}}">${{esc(hit.file)}}</div>
          <div class="hit-meta">
            <span>Page ${{hit.page}}</span>
            <span class="score">${{hit.score.toFixed(1)}}</span>
          </div>
        </div>
        <div class="bar"><div class="bar-fill" style="width:${{pct}}%"></div></div>
      </div>`;
    card.onclick = () => select(idx);
    hitList.appendChild(card);
  }});
}}

function select(idx) {{
  if (!data.hits.length) {{
    stageBar.style.display = "none";
    frame.style.display = "none";
    emptyState.style.display = "block";
    return;
  }}
  selected = Math.max(0, Math.min(data.hits.length - 1, idx));
  const hit = data.hits[selected];
  stageBar.style.display = "flex";
  frame.style.display = "inline-block";
  emptyState.style.display = "none";
  activeFile.textContent = `${{hit.file}} · Page ${{hit.page}}`;
  activeMetrics.textContent =
    `Patches ${{hit.grid_w}}×${{hit.grid_h}} · MaxSim ${{hit.score.toFixed(1)}}`;
  renderList();
  applyMode();
}}

function setMode(next) {{
  mode = next;
  modeButtons.forEach(btn => btn.classList.toggle("active", btn.dataset.mode === next));
  applyMode();
}}

modeButtons.forEach(btn => btn.onclick = () => setMode(btn.dataset.mode));
let dragging = false;
splitHandle.onpointerdown = e => {{ dragging = true; splitHandle.setPointerCapture(e.pointerId); }};
splitHandle.onpointermove = e => {{
  if (!dragging) return;
  const r = frame.getBoundingClientRect();
  splitRatio = Math.max(0.08, Math.min(0.92, (e.clientX - r.left) / r.width));
  applyMode();
}};
splitHandle.onpointerup = () => {{ dragging = false; }};
window.addEventListener("keydown", e => {{
  if (e.key === "ArrowDown") {{ e.preventDefault(); select(selected + 1); }}
  else if (e.key === "ArrowUp") {{ e.preventDefault(); select(selected - 1); }}
  else if (e.key === "h" || e.key === "H") setMode("heatmap");
  else if (e.key === "s" || e.key === "S") setMode("split");
  else if (e.key === "o" || e.key === "O") setMode("original");
  else if (e.key === "c" || e.key === "C") setMode("crop");
}});
select(0);
</script>
</body>
</html>
"""


def export_gallery(
    root_dir: Path,
    output_dir: Path,
    query: str,
    model_id: str,
    response: SearchResponse,
    *,
    title: str | None = None,
    opacity: float = 0.72,
    max_side: int = 1400,
    padding: float = 0.04,
) -> ExportResult:
    """Export ranked visual search hits and red-gold heatmaps as a static HTML/PNG bundle."""
    if not (0.1 <= opacity <= 1.0):
        raise ValueError(f"opacity must be between 0.1 and 1.0, got {opacity}")
    if not (256 <= max_side <= 3200):
        raise ValueError(f"max_side must be between 256 and 3200, got {max_side}")
    if not (0.0 <= padding <= 0.25):
        raise ValueError(f"padding must be between 0.0 and 0.25, got {padding}")

    out_dir = output_dir.resolve()
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    gallery_title = title.strip() if title and title.strip() else f"visgrep — {query}"

    hits_payload: list[dict[str, Any]] = []
    for rank, hit in enumerate(response.hits, start=1):
        doc_path = resolve_safe_document(root_dir, hit.page.rel_path)
        orig_img = render_single_page(doc_path, hit.page.page_num, max_side=max_side)
        hot_regions = extract_hot_regions(hit.patch_scores)
        top_bbox = hot_regions[0] if hot_regions else _FULL_PAGE_BBOX

        heat_img = compose_red_gold_overlay(
            orig_img,
            hit.patch_scores,
            opacity=opacity,
            bbox=hot_regions[0] if hot_regions else None,
        )
        crop_img, bbox_rel, _ = crop_evidence_region(orig_img, top_bbox, padding=padding)

        orig_rel = f"assets/hit_{rank:02d}_orig.png"
        heat_rel = f"assets/hit_{rank:02d}_heat.png"
        crop_rel = f"assets/hit_{rank:02d}_crop.png"
        orig_img.save(out_dir / orig_rel, format="PNG")
        heat_img.save(out_dir / heat_rel, format="PNG")
        crop_img.save(out_dir / crop_rel, format="PNG")

        hits_payload.append(
            {
                "rank": rank,
                "file": hit.page.rel_path,
                "page": hit.page.page_num,
                "score": round(hit.score, 3),
                "grid_h": hit.page.grid_h,
                "grid_w": hit.page.grid_w,
                "original_image": orig_rel,
                "heatmap_image": heat_rel,
                "crop_image": crop_rel,
                "hot_regions": hot_regions,
                "crop_bbox_rel": bbox_rel,
                "fallback_full_page": not bool(hot_regions),
            }
        )

    payload: dict[str, Any] = {
        "title": gallery_title,
        "query": query,
        "model_id": model_id,
        "model_short": _short_model(model_id),
        "total_pages": response.total_pages,
        "elapsed_ms": round(response.elapsed_ms, 2),
        "hits": hits_payload,
    }

    data_path = out_dir / "data.json"
    html_path = out_dir / "index.html"
    data_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(_render_gallery_html(gallery_title, payload), encoding="utf-8")

    return ExportResult(
        output_dir=out_dir,
        index_html=html_path,
        data_json=data_path,
        num_hits=len(hits_payload),
        total_pages=response.total_pages,
        query=query,
    )
