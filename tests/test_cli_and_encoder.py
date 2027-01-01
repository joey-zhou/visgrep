"""Tests for license enforcement, Hub fallbacks, sm_75 adaptation, CLI, and stdio MCP."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visgrep import cli
from visgrep.encoder import (
    DEFAULT_MODEL_ID,
    RECOMMENDED_APACHE_MODELS,
    LicenseViolationError,
    ModelAccessError,
    VisualEncoder,
    build_orthogonal_projection,
    format_hub_access_error,
    select_runtime_config,
    validate_model_license,
)
from visgrep.mcp import INVALID_PARAMS, METHOD_NOT_FOUND, PARSE_ERROR, McpServer, serve_mcp_stdio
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
        "zzq980308/colqwen35-nano-zh-0.8b",
        "zzq980308/colqwen35-nano-zh-2b",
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


def test_default_model_and_hub_401_404_error_messages() -> None:
    assert DEFAULT_MODEL_ID == "Qwen/Qwen3.5-0.8B"
    assert "zzq980308/colqwen35-nano-zh-0.8b" in RECOMMENDED_APACHE_MODELS

    class _FakeResp:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    class _FakeHttpError(RuntimeError):
        def __init__(self, status_code: int) -> None:
            super().__init__(f"{status_code} Client Error")
            self.response = _FakeResp(status_code)

    class GatedRepoError(RuntimeError):
        pass

    class RepositoryNotFoundError(RuntimeError):
        pass

    # Wrapped cause chains from transformers must still resolve to readable hints.
    wrapped_401 = OSError("failed to load")
    wrapped_401.__cause__ = _FakeHttpError(401)
    msg_401 = format_hub_access_error("zzq980308/colqwen35-nano-zh-0.8b", wrapped_401)
    assert msg_401 is not None and "401" in msg_401 and "HF_TOKEN" in msg_401
    assert DEFAULT_MODEL_ID in msg_401

    msg_gated = format_hub_access_error("org/gated-model", GatedRepoError("gated"))
    assert msg_gated is not None and "401" in msg_gated

    msg_404 = format_hub_access_error("org/missing", RepositoryNotFoundError("missing"))
    assert msg_404 is not None and "404" in msg_404 and DEFAULT_MODEL_ID in msg_404

    assert format_hub_access_error("org/ok", RuntimeError("out of memory")) is None

    encoder = VisualEncoder(model_id="org/missing")

    def _boom(*args, **kwargs):
        raise _FakeHttpError(404)

    with pytest.raises(ModelAccessError, match="404"):
        encoder._load_pretrained(_boom, "org/missing")


def test_mcp_stdio_protocol_tools_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "deck.pdf"
    Image.new("RGB", (480, 320), color=(245, 245, 245)).save(pdf_path, "PDF")
    img_path = tmp_path / "chart.png"
    Image.new("RGB", (480, 320), color=(230, 240, 250)).save(img_path, "PNG")

    rng = np.random.default_rng(17)
    page_vec = rng.standard_normal((16, 128), dtype=np.float32)
    flat_vec = np.ones((16, 128), dtype=np.float32)
    with BinaryIndexStore(tmp_path).open(create=True) as store:
        store.set_meta(model_id=DEFAULT_MODEL_ID, dim=128, patch_budget=720)
        store.upsert_file_pages("deck.pdf", "cafebabe", [(1, 4, 4, pack_binary(page_vec))])
        store.upsert_file_pages("chart.png", "feedface", [(1, 4, 4, pack_binary(flat_vec))])

    parser = cli.build_parser()
    parsed = parser.parse_args(["mcp", str(tmp_path), "--device", "cpu"])
    assert parsed.command == "mcp" and parsed.device == "cpu"

    server = McpServer(tmp_path, device="cpu")
    init = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert init is not None
    assert init["result"]["protocolVersion"] == "2024-11-05"
    assert init["result"]["serverInfo"]["name"] == "visgrep"
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {},
    }

    listed = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert listed is not None
    tool_names = [t["name"] for t in listed["result"]["tools"]]
    assert tool_names == [
        "visgrep_search",
        "visgrep_info",
        "visgrep_render_page",
        "visgrep_crop_evidence",
    ]

    info_res = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "visgrep_info", "arguments": {}},
        }
    )
    assert info_res is not None and info_res["result"]["isError"] is False
    info_data = json.loads(info_res["result"]["content"][0]["text"])
    assert info_data["num_pages"] == 2 and info_data["model_id"] == DEFAULT_MODEL_ID

    # Standalone indexed image files are also renderable through visgrep_render_page.
    img_render = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 41,
            "method": "tools/call",
            "params": {
                "name": "visgrep_render_page",
                "arguments": {"file": "chart.png", "page": 1, "max_side": 320},
            },
        }
    )
    assert img_render is not None and img_render["result"]["isError"] is False

    render_res = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "visgrep_render_page",
                "arguments": {"file": "deck.pdf", "page": 1, "max_side": 320},
            },
        }
    )
    assert render_res is not None and render_res["result"]["isError"] is False
    img_block = render_res["result"]["content"][0]
    assert img_block["type"] == "image" and img_block["mimeType"] == "image/png"
    assert base64.b64decode(img_block["data"])[:8] == b"\x89PNG\r\n\x1a\n"

    # Path traversal must be rejected as a tool error instead of reading outside root.
    bad_path = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "visgrep_render_page",
                "arguments": {"file": "../outside.pdf", "page": 1},
            },
        }
    )
    assert bad_path is not None and bad_path["result"]["isError"] is True

    # Protocol error codes for bad JSON, unknown method, and unknown tool.
    assert server.handle_line("{bad")["error"]["code"] == PARSE_ERROR  # type: ignore[index]
    assert (
        server.handle_message({"jsonrpc": "2.0", "id": 7, "method": "nope"})["error"]["code"]  # type: ignore[index]
        == METHOD_NOT_FOUND
    )
    assert (
        server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "unknown_tool", "arguments": {}},
            }
        )["error"]["code"]  # type: ignore[index]
        == INVALID_PARAMS
    )

    # Full stdio round-trip with noisy print() during search must keep stdout clean JSON-RPC.
    def _noisy_encode(self: VisualEncoder, q: str) -> np.ndarray:
        print("progress bar noise")
        return page_vec[:2]

    monkeypatch.setattr(VisualEncoder, "encode_query", _noisy_encode)
    in_buf = io.BytesIO(
        (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {
                        "name": "visgrep_search",
                        "arguments": {"query": "柱状图", "top_k": 1},
                    },
                },
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
    )
    out_buf = io.BytesIO()
    err_buf = io.StringIO()
    assert serve_mcp_stdio(tmp_path, stdin=in_buf, stdout=out_buf, stderr=err_buf) == 0
    assert "progress bar noise" in err_buf.getvalue()
    frames = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines()]
    assert len(frames) == 1
    search_data = json.loads(frames[0]["result"]["content"][0]["text"])
    assert search_data["hits"][0]["file"] == "deck.pdf"
    assert search_data["hits"][0]["score"] == 256.0

    # Hub 401/404 failure during search surfaces as readable MCP tool error.
    def _deny_encode(self: VisualEncoder, q: str) -> np.ndarray:
        raise ModelAccessError(f"Cannot load model: HTTP 401; use --model {DEFAULT_MODEL_ID}")

    monkeypatch.setattr(VisualEncoder, "encode_query", _deny_encode)
    denied = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "visgrep_search", "arguments": {"query": "chart"}},
        }
    )
    assert denied is not None and denied["result"]["isError"] is True
    assert "HTTP 401" in denied["result"]["content"][0]["text"]

    # visgrep_crop_evidence crops hot regions, writes optional overlay, and blocks traversal.
    monkeypatch.setattr(VisualEncoder, "encode_query", lambda self, q: page_vec[:2])
    crop_res = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "visgrep_crop_evidence",
                "arguments": {
                    "query": "bar chart",
                    "top_k": 1,
                    "padding": 0.04,
                    "include_overlay": True,
                },
            },
        }
    )
    assert crop_res is not None and crop_res["result"]["isError"] is False
    crop_data = json.loads(crop_res["result"]["content"][0]["text"])
    assert len(crop_data["crops"]) == 1
    first_crop = crop_data["crops"][0]
    assert first_crop["file"] == "deck.pdf"
    assert Path(first_crop["crop_path"]).is_file()
    assert Path(first_crop["overlay_path"]).is_file()
    assert 0.0 <= first_crop["bbox_rel"]["x1"] < first_crop["bbox_rel"]["x2"] <= 1.0

    # Constant-vector page has no hot cluster and must fall back cleanly to full-page crop.
    monkeypatch.setattr(VisualEncoder, "encode_query", lambda self, q: flat_vec[:2])
    flat_crop = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "visgrep_crop_evidence", "arguments": {"query": "blank"}},
        }
    )
    assert flat_crop is not None and flat_crop["result"]["isError"] is False
    flat_data = json.loads(flat_crop["result"]["content"][0]["text"])
    assert flat_data["crops"][0]["file"] == "chart.png"
    assert flat_data["crops"][0]["fallback_full_page"] is True

    bad_out = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "visgrep_crop_evidence",
                "arguments": {"query": "x", "output_dir": "../escape"},
            },
        }
    )
    assert bad_out is not None and bad_out["result"]["isError"] is True

    # CLI export-gallery emits a static zero-backend folder with JSON summary.
    gallery_dir = tmp_path / "share_gallery"
    rc_gallery = cli.main(
        ["export-gallery", str(tmp_path), "blank", "-o", str(gallery_dir), "-k", "1", "--json"]
    )
    assert rc_gallery == 0
    assert (gallery_dir / "index.html").is_file()
    assert (gallery_dir / "data.json").is_file()
    assert (gallery_dir / "assets" / "hit_01_heat.png").is_file()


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
