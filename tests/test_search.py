"""Tests for 1-bit packing, bitwise Hamming MaxSim equivalence, and 1,000-page CPU latency."""

from __future__ import annotations

import time

import numpy as np
import pytest

from visgrep.search import (
    compute_page_patch_scores,
    hamming_maxsim_page,
    score_pages_hamming,
)
from visgrep.store import pack_binary, unpack_signs


def _naive_binary_sign_maxsim(q_float: np.ndarray, p_float: np.ndarray) -> float:
    """Reference float sign dot-product MaxSim without bit packing."""
    q_sign = np.where(q_float >= 0, 1.0, -1.0)
    p_sign = np.where(p_float >= 0, 1.0, -1.0)
    sim = q_sign @ p_sign.T
    return float(sim.max(axis=1).sum())


@pytest.mark.parametrize("dim", [128, 64, 24])
def test_pack_unpack_and_hamming_maxsim_exact_equivalence(dim: int) -> None:
    rng = np.random.default_rng(42 + dim)
    q_float = rng.standard_normal((12, dim), dtype=np.float32)
    # Include exact zeros to confirm `>= 0` maps consistently to +1.
    q_float[0, 0] = 0.0
    p_float = rng.standard_normal((85, dim), dtype=np.float32)
    p_float[0, 0] = 0.0

    q_packed = pack_binary(q_float)
    p_packed = pack_binary(p_float)
    assert q_packed.shape == (12, dim // 8)
    assert np.array_equal(unpack_signs(q_packed), np.where(q_float >= 0, 1, -1))

    expected = _naive_binary_sign_maxsim(q_float, p_float)
    actual_page = hamming_maxsim_page(q_packed, p_packed)
    actual_batch = float(score_pages_hamming(q_packed, p_packed, np.array([0], dtype=np.int64))[0])

    assert actual_page == expected
    assert actual_batch == expected


def test_score_pages_hamming_variable_page_lengths_and_patch_attribution() -> None:
    rng = np.random.default_rng(7)
    dim = 128
    q_float = rng.standard_normal((10, dim), dtype=np.float32)
    page_floats = [
        rng.standard_normal((16, dim), dtype=np.float32),
        rng.standard_normal((24, dim), dtype=np.float32),
        rng.standard_normal((12, dim), dtype=np.float32),
    ]
    # Make patch (2, 1) of page 1 an exact copy of query token 0 so it must peak there.
    page_floats[1][2 * 4 + 1] = q_float[0]

    q_packed = pack_binary(q_float)
    packed_pages = [pack_binary(p) for p in page_floats]
    packed_all = np.vstack(packed_pages)
    starts = np.array([0, 16, 40], dtype=np.int64)

    batch_scores = score_pages_hamming(q_packed, packed_all, starts, block_pages=2)
    expected = np.array([_naive_binary_sign_maxsim(q_float, p) for p in page_floats])
    assert np.array_equal(batch_scores, expected)

    grid = compute_page_patch_scores(q_packed, packed_pages[1], grid_h=6, grid_w=4)
    assert grid.shape == (6, 4)
    assert float(grid[2, 1]) == float(dim)
    assert np.unravel_index(int(np.argmax(grid)), grid.shape) == (2, 1)


def test_1000_page_cpu_hamming_maxsim_under_300ms() -> None:
    rng = np.random.default_rng(2026)
    num_pages = 1000
    patches_per_page = 720
    row_bytes = 16  # 128-dim 1-bit => 11.52 KB/page

    packed_all = rng.integers(
        0, 256, size=(num_pages * patches_per_page, row_bytes), dtype=np.uint8
    )
    page_starts = np.arange(num_pages, dtype=np.int64) * patches_per_page
    q_packed = rng.integers(0, 256, size=(16, row_bytes), dtype=np.uint8)

    # Warm up LUT and allocator once, then measure steady-state CPU query latency.
    _ = score_pages_hamming(q_packed, packed_all[: patches_per_page * 4], page_starts[:4])

    t0 = time.perf_counter()
    scores = score_pages_hamming(q_packed, packed_all, page_starts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert scores.shape == (num_pages,)
    assert elapsed_ms < 300.0, f"1,000-page CPU Hamming MaxSim took {elapsed_ms:.1f} ms (>= 300 ms)"


def test_pack_binary_rejects_invalid_shape() -> None:
    with pytest.raises(ValueError, match="2D"):
        pack_binary(np.zeros((128,), dtype=np.float32))
    with pytest.raises(ValueError, match="multiple of 8"):
        pack_binary(np.zeros((4, 100), dtype=np.float32))
