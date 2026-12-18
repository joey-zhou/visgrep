"""Tests for license enforcement, sm_75 hardware adaptation, CLI parsing, and JSON output."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visgrep import cli
from visgrep.encoder import (
    LicenseViolationError,
    VisualEncoder,
    build_orthogonal_projection,
    select_runtime_config,
    validate_model_license,
)
from visgrep.store import BinaryIndexStore, pack_binary


@pytest.mark.parametrize(
    "bad_model",
    [
        "vidore/colqwen2.5-v0.2",
        "ColQwen2.5-v0.1",
        "vidore/colpali-v1.3",
        "byaldi-colqwen2",
    ],
)
def test_license_guard_blocks_non_commercial_models(bad_model: str) -> None:
    with pytest.raises(LicenseViolationError):
        validate_model_license(bad_model)


@pytest.mark.parametrize(
    "good_model",
    [
        "joey-zhou/colqwen35-nano-zh-0.8b",
        "joey-zhou/colqwen35-nano-zh-2b",
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3-VL-2B-Instruct",
    ],
)
def test_license_guard_allows_apache_models(good_model: str) -> None:
    validate_model_license(good_model)


def test_runtime_config_adapts_sm75_ampere_mps_and_cpu() -> None:
    turing = select_runtime_config(
        device="cuda",
        capability=(7, 5),
        vram_gb=11.0,
        flash_attn_available=True,
    )
    assert turing.dtype_name == "float16"
    assert turing.attn_implementation == "sdpa"
    assert turing.batch_size == 2

    ampere_fa2 = select_runtime_config(
        device="cuda",
        capability=(8, 6),
        vram_gb=24.0,
        flash_attn_available=True,
    )
    assert ampere_fa2.dtype_name == "bfloat16"
    assert ampere_fa2.attn_implementation == "flash_attention_2"
    assert ampere_fa2.batch_size == 4

    ampere_no_fa2 = select_runtime_config(
        device="cuda",
        capability=(8, 0),
        vram_gb=24.0,
        flash_attn_available=False,
    )
    assert ampere_no_fa2.dtype_name == "bfloat16"
    assert ampere_no_fa2.attn_implementation == "sdpa"

    mps = select_runtime_config(device="mps")
    assert mps.dtype_name == "float16" and mps.attn_implementation == "sdpa"

    cpu = select_runtime_config(device="cpu")
    assert cpu.dtype_name == "float32" and cpu.batch_size == 1


def test_orthogonal_projection_is_deterministic_and_orthonormal() -> None:
    p1 = build_orthogonal_projection(1024, 128, "visgrep:test")
    p2 = build_orthogonal_projection(1024, 128, "visgrep:test")
    assert np.array_equal(p1, p2)
    gram = p1.T @ p1
    assert np.allclose(gram, np.eye(128, dtype=np.float32), atol=1e-5)


def test_cli_parser_json_outputs_and_license_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = cli.build_parser()
    parsed = parser.parse_args(
        ["search", str(tmp_path), "毛利率", "-k", "3", "--json", "--preview"]
    )
    assert parsed.command == "search"
    assert parsed.top_k == 3
    assert parsed.json is True and parsed.preview is True

    # CLI must refuse non-commercial models immediately with exit code 2.
    rc_bad = cli.main(["index", str(tmp_path), "--model", "vidore/colqwen2.5-v0.2"])
    assert rc_bad == 2
    assert "non-commercial" in capsys.readouterr().err.lower()

    # Build a tiny pre-indexed store and verify `info --json` and `search --json` schemas.
    rng = np.random.default_rng(9)
    page_vec = rng.standard_normal((16, 128), dtype=np.float32)
    with BinaryIndexStore(tmp_path).open(create=True) as store:
        store.set_meta(model_id="Qwen/Qwen3.5-0.8B", dim=128, patch_budget=720)
        store.upsert_file_pages("report.pdf", "deadbeef", [(1, 4, 4, pack_binary(page_vec))])

    rc_info = cli.main(["info", str(tmp_path), "--json"])
    assert rc_info == 0
    info_payload = json.loads(capsys.readouterr().out)
    assert info_payload["num_pages"] == 1
    assert info_payload["model_id"] == "Qwen/Qwen3.5-0.8B"
    assert info_payload["compression_ratio"] == 32.0

    monkeypatch.setattr(VisualEncoder, "encode_query", lambda self, q: page_vec[:2])
    rc_search = cli.main(["search", str(tmp_path), "bar chart", "-k", "1", "--json"])
    assert rc_search == 0
    search_payload = json.loads(capsys.readouterr().out)
    assert search_payload["query"] == "bar chart"
    assert search_payload["total_pages"] == 1
    assert len(search_payload["hits"]) == 1
    hit = search_payload["hits"][0]
    assert hit["file"] == "report.pdf"
    assert hit["page"] == 1
    assert hit["score"] == 256.0
    assert isinstance(hit["hot_regions"], list)


@pytest.mark.slow
def test_real_apache_vlm_gpu_end_to_end(tmp_path: Path) -> None:
    """Integration test loading real Apache-2.0 Qwen/Qwen3.5-0.8B weights on local GPU/CPU."""
    model_id = os.environ.get("VISGREP_TEST_MODEL", "Qwen/Qwen3.5-0.8B")
    encoder = VisualEncoder(model_id=model_id)
    img = Image.new("RGB", (640, 480), color=(255, 255, 255))
    encoded = encoder.encode_images([img])
    assert len(encoded) == 1
    assert encoded[0].embeddings.shape[1] == 128
    assert encoded[0].grid_h * encoded[0].grid_w > 0

    q_vecs = encoder.encode_query("financial bar chart 财务柱状图")
    assert q_vecs.ndim == 2 and q_vecs.shape[1] == 128
