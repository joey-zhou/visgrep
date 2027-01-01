"""Tests for bilinear patch heatmap projection boundaries and loopback preview server."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visgrep.encoder import l2_normalize
from visgrep.gallery import export_gallery
from visgrep.preview import (
    PreviewServer,
    compose_red_gold_overlay,
    crop_evidence_region,
    extract_hot_regions,
    focus_patch_scores,
    normalize_patch_scores,
    project_patch_heatmap,
)
from visgrep.search import SearchHit, SearchResponse
from visgrep.store import PageRecord


def test_project_patch_heatmap_boundaries_and_quadrant_accuracy() -> None:
    # 1x1, 1xN, Nx1, and constant matrices must stay finite within [0, 1].
    assert np.all(project_patch_heatmap(np.array([[5.0]]), 16, 12) == 0.0)
    row_proj = project_patch_heatmap(np.array([[0.0, 10.0, 20.0]]), 30, 10)
    assert row_proj.shape == (10, 30)
    assert row_proj[5, 0] < row_proj[5, 15] < row_proj[5, 29]

    col_proj = project_patch_heatmap(np.array([[20.0], [10.0], [0.0]]), 10, 30)
    assert col_proj.shape == (30, 10)
    assert col_proj[0, 5] > col_proj[15, 5] > col_proj[29, 5]

    # Single bright patch in bottom-right corner must peak in bottom-right pixels.
    grid = np.zeros((4, 4), dtype=np.float32)
    grid[3, 3] = 100.0
    hm = project_patch_heatmap(grid, 80, 60)
    assert hm.shape == (60, 80)
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
    assert hm[55, 75] > 0.95
    assert hm[5, 5] < 0.05

    # Focused heatmap must zero out low-level background noise while retaining the peak.
    noisy = np.full((10, 10), 10.0, dtype=np.float32)
    noisy[2:4, 6:8] = 50.0
    focused = focus_patch_scores(noisy)
    assert float(focused[0, 0]) == 0.0
    assert float(focused[2, 6]) == pytest.approx(1.0)

    regions = extract_hot_regions(grid, threshold=0.55)
    assert len(regions) == 1
    assert regions[0]["x1"] == 0.75 and regions[0]["y1"] == 0.75
    assert regions[0]["x2"] == 1.0 and regions[0]["y2"] == 1.0

    with pytest.raises(ValueError):
        project_patch_heatmap(grid, 0, 10)


def test_nan_inf_and_low_variance_protection() -> None:
    # Aligns with colpali#434: non-finite or flat patch grids never emit NaN heatmaps.
    all_nan = np.full((4, 4), np.nan, dtype=np.float32)
    assert np.all(normalize_patch_scores(all_nan) == 0.0)
    assert np.all(focus_patch_scores(all_nan) == 0.0)
    assert np.all(project_patch_heatmap(all_nan, 20, 16) == 0.0)
    assert extract_hot_regions(all_nan) == []

    mixed = np.array(
        [
            [np.nan, -np.inf, 10.0],
            [10.0, 20.0, np.inf],
        ],
        dtype=np.float32,
    )
    norm = normalize_patch_scores(mixed)
    assert np.all(np.isfinite(norm))
    assert float(norm.min()) == 0.0 and float(norm.max()) == 1.0
    assert float(norm[0, 0]) == 0.0  # NaN collapses to minimum instead of fake hot peak.
    assert float(norm[1, 2]) == 1.0
    regions = extract_hot_regions(mixed)
    assert all(np.isfinite(v) for reg in regions for v in reg.values())

    low_var = np.full((6, 6), 128.0, dtype=np.float32)
    low_var[0, 0] = 128.0 + 1e-7
    assert np.all(normalize_patch_scores(low_var) == 0.0)

    # Encoder L2 normalization must sanitize NaN/Inf/zero rows cleanly.
    vecs = np.array(
        [
            [0.0, 0.0, 0.0],
            [np.nan, 1.0, 2.0],
            [np.inf, 0.0, -np.inf],
            [3.0, 4.0, 0.0],
        ],
        dtype=np.float32,
    )
    unit = l2_normalize(vecs)
    assert np.all(np.isfinite(unit))
    assert np.allclose(unit[0], 0.0)
    assert np.allclose(unit[2], 0.0)
    assert np.allclose(np.linalg.norm(unit[3]), 1.0, atol=1e-6)


def test_overlay_crop_and_static_gallery_export(tmp_path: Path) -> None:
    img_path = tmp_path / "slide.png"
    Image.new("RGB", (400, 300), color=(248, 248, 248)).save(img_path)

    grid = np.zeros((4, 4), dtype=np.float32)
    grid[2:, 2:] = 100.0
    base_img = Image.open(img_path)
    overlay = compose_red_gold_overlay(
        base_img, grid, bbox={"x1": 0.5, "y1": 0.5, "x2": 1.0, "y2": 1.0}
    )
    assert overlay.mode == "RGB" and overlay.size == (400, 300)

    cropped, rel_box, px_box = crop_evidence_region(
        base_img,
        {"x1": 0.5, "y1": 0.5, "x2": 1.0, "y2": 1.0},
        padding=0.05,
    )
    assert rel_box["x1"] == pytest.approx(0.45)
    assert rel_box["x2"] == 1.0 and rel_box["y2"] == 1.0
    assert cropped.size == (px_box["x2"] - px_box["x1"], px_box["y2"] - px_box["y1"])

    with pytest.raises(ValueError, match="padding"):
        crop_evidence_region(
            base_img, {"x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.5}, padding=float("nan")
        )

    hit = SearchHit(
        page=PageRecord(
            page_id=1,
            rel_path="slide.png",
            file_sha256="abc",
            page_num=1,
            grid_h=4,
            grid_w=4,
            num_patches=16,
            byte_offset=0,
            byte_length=256,
        ),
        score=256.0,
        patch_scores=grid,
    )
    out_dir = tmp_path / "gallery"
    query = "</script><img src=x onerror=alert(1)> 柱状图"
    result = export_gallery(
        tmp_path,
        out_dir,
        query,
        "Qwen/Qwen3.5-0.8B",
        SearchResponse(hits=[hit], total_pages=1, elapsed_ms=4.2),
        title="Demo <Gallery>",
    )
    assert result.index_html.is_file() and result.data_json.is_file()
    data = json.loads(result.data_json.read_text(encoding="utf-8"))
    assert data["hits"][0]["original_image"] == "assets/hit_01_orig.png"
    assert (out_dir / data["hits"][0]["heatmap_image"]).is_file()
    assert (out_dir / data["hits"][0]["crop_image"]).is_file()
    # No absolute local paths leaked into shareable metadata.
    assert str(tmp_path) not in result.data_json.read_text(encoding="utf-8")

    html_text = result.index_html.read_text(encoding="utf-8")
    assert "Demo &lt;Gallery&gt;" in html_text
    assert "<\\/script>" in html_text
    assert "</script><img" not in html_text


def test_preview_server_serves_html_state_png_and_blocks_traversal(tmp_path: Path) -> None:
    pdf_path = tmp_path / "chart.pdf"
    Image.new("RGB", (400, 300), color=(250, 250, 250)).save(pdf_path, "PDF")

    initial_state = {
        "query": "gross margin chart",
        "model_id": "zzq980308/colqwen35-nano-zh-0.8b",
        "total_pages": 1,
        "elapsed_ms": 12.5,
        "hits": [
            {
                "file": "chart.pdf",
                "page": 1,
                "score": 1280.0,
                "grid_h": 4,
                "grid_w": 4,
                "patch_scores": [[0.0, 0.1, 0.2, 0.3]] * 4,
                "hot_regions": [],
            }
        ],
    }

    server = PreviewServer(tmp_path, initial_state=initial_state, port=0)
    base_url = server.start_background()
    try:
        assert base_url.startswith("http://127.0.0.1:")

        with urllib.request.urlopen(f"{base_url}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "heatCanvas" in html

        with urllib.request.urlopen(f"{base_url}/api/state") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["query"] == "gross margin chart"
            assert len(data["hits"]) == 1

        with urllib.request.urlopen(f"{base_url}/api/page?file=chart.pdf&page=1") as resp:
            png_bytes = resp.read()
            assert resp.status == 200
            assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        with urllib.request.urlopen(f"{base_url}/api/thumb?file=chart.pdf&page=1") as resp:
            thumb_bytes = resp.read()
            assert resp.status == 200
            assert thumb_bytes[:8] == b"\x89PNG\r\n\x1a\n"

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/api/page?file=../secret.pdf&page=1")
        assert exc_info.value.code == 403
    finally:
        server.close()
