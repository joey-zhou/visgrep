"""Tests for bilinear patch heatmap projection boundaries and loopback preview server."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visgrep.preview import (
    PreviewServer,
    extract_hot_regions,
    focus_patch_scores,
    project_patch_heatmap,
)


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


def test_preview_server_serves_html_state_png_and_blocks_traversal(tmp_path: Path) -> None:
    pdf_path = tmp_path / "chart.pdf"
    Image.new("RGB", (400, 300), color=(250, 250, 250)).save(pdf_path, "PDF")

    initial_state = {
        "query": "gross margin chart",
        "model_id": "joey-zhou/colqwen35-nano-zh-0.8b",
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
