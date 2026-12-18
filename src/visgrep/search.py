"""Vectorized bitwise Hamming MaxSim search engine with 2D patch attribution."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from visgrep.store import BinaryIndexStore, PageRecord, pack_binary

try:
    import visgrep_core as _rust_core  # Optional PyO3 SIMD accelerator (M3)
except ImportError:  # pragma: no cover - optional native extension
    _rust_core = None

# 8-bit popcount lookup table for NumPy <2.0 fallback and non-64-bit aligned widths.
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_HAS_BITWISE_COUNT = hasattr(np, "bitwise_count")

DEFAULT_BLOCK_PAGES = 64
_PARALLEL_PAGE_THRESHOLD = 128


@dataclass(frozen=True)
class SearchHit:
    """Single ranked page match returned by Hamming MaxSim search."""

    page: PageRecord
    score: float
    patch_scores: np.ndarray  # shape (grid_h, grid_w), float32


@dataclass(frozen=True)
class SearchResponse:
    """Complete search output including timing and indexed page count."""

    hits: list[SearchHit]
    total_pages: int
    elapsed_ms: float


def _as_packed_query(query: np.ndarray, row_bytes: int) -> np.ndarray:
    """Accept either float `(Q, D)` vectors or already bit-packed `uint8` `(Q, D//8)`."""
    arr = np.asarray(query)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D query array, got shape {arr.shape}")
    if arr.dtype == np.uint8 and arr.shape[1] == row_bytes:
        return np.ascontiguousarray(arr)
    packed = pack_binary(arr)
    if packed.shape[1] != row_bytes:
        raise ValueError(
            f"Query packed width {packed.shape[1]} bytes does not match index {row_bytes} bytes"
        )
    return np.ascontiguousarray(packed)


def pairwise_hamming_distance(q_packed: np.ndarray, p_packed: np.ndarray) -> np.ndarray:
    """Compute exact pairwise Hamming distance matrix `(Q, P)` via XOR + popcount."""
    q_arr = np.ascontiguousarray(q_packed, dtype=np.uint8)
    p_arr = np.ascontiguousarray(p_packed, dtype=np.uint8)
    if q_arr.ndim != 2 or p_arr.ndim != 2 or q_arr.shape[1] != p_arr.shape[1]:
        raise ValueError(
            f"Incompatible shapes for Hamming distance: {q_arr.shape} vs {p_arr.shape}"
        )

    row_bytes = q_arr.shape[1]
    if _HAS_BITWISE_COUNT and row_bytes % 8 == 0:
        xor64 = np.bitwise_xor(q_arr.view(np.uint64)[:, None, :], p_arr.view(np.uint64)[None, :, :])
        return np.bitwise_count(xor64).sum(axis=-1, dtype=np.int32)

    xor = np.bitwise_xor(q_arr[:, None, :], p_arr[None, :, :])
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(xor).sum(axis=-1, dtype=np.int32)
    return POPCOUNT_LUT[xor].sum(axis=-1, dtype=np.int32)


def hamming_maxsim_page(q_packed: np.ndarray, p_packed: np.ndarray) -> float:
    """Compute exact binary MaxSim for one page: `sum_i max_j (dim - 2 * hd(q_i, p_j))`."""
    if q_packed.shape[0] == 0 or p_packed.shape[0] == 0:
        return 0.0
    dim = q_packed.shape[1] * 8
    hd = pairwise_hamming_distance(q_packed, p_packed)
    # Since similarity = dim - 2 * hd, maximizing similarity per query token equals minimizing hd.
    min_hd = hd.min(axis=1)
    return float(q_packed.shape[0] * dim - 2 * int(min_hd.sum()))


def compute_page_patch_scores(
    q_packed: np.ndarray,
    p_packed: np.ndarray,
    grid_h: int,
    grid_w: int,
) -> np.ndarray:
    """Compute per-patch peak similarity matrix `(grid_h, grid_w)` for heatmap projection."""
    expected = grid_h * grid_w
    if expected <= 0:
        raise ValueError(f"Invalid patch grid dimensions: ({grid_h}, {grid_w})")
    if q_packed.shape[0] == 0 or p_packed.shape[0] == 0:
        return np.zeros((grid_h, grid_w), dtype=np.float32)

    dim = q_packed.shape[1] * 8
    hd = pairwise_hamming_distance(q_packed, p_packed)
    # Each visual patch gets its highest similarity across all query tokens.
    patch_sim = (dim - 2 * hd.min(axis=0)).astype(np.float32)

    if patch_sim.size == expected:
        return patch_sim.reshape(grid_h, grid_w)
    if patch_sim.size > expected:
        return patch_sim[:expected].reshape(grid_h, grid_w)

    padded = np.full(expected, float(patch_sim.min()), dtype=np.float32)
    padded[: patch_sim.size] = patch_sim
    return padded.reshape(grid_h, grid_w)


def _score_page_range(
    q_arr: np.ndarray,
    p_arr: np.ndarray,
    starts: np.ndarray,
    p0: int,
    p1: int,
    block_pages: int,
) -> np.ndarray:
    """Score pages `[p0, p1)` with preallocated scratch buffers (GIL-free NumPy ufuncs)."""
    num_queries, row_bytes = q_arr.shape
    dim = row_bytes * 8
    num_pages_total = int(len(starts))
    total_patches = p_arr.shape[0]
    base_score = num_queries * dim
    hd_dtype = np.uint8 if dim <= 255 else np.uint16

    use_u64 = _HAS_BITWISE_COUNT and row_bytes % 8 == 0
    q_view = q_arr.view(np.uint64) if use_u64 else q_arr
    p_view = p_arr.view(np.uint64) if use_u64 else p_arr
    cols = q_view.shape[1]

    out = np.empty(p1 - p0, dtype=np.float32)
    step = max(1, block_pages)
    xor_buf: np.ndarray | None = None
    cnt_buf: np.ndarray | None = None
    hd_buf: np.ndarray | None = None

    for b0 in range(p0, p1, step):
        b1 = min(b0 + step, p1)
        s0 = int(starts[b0])
        s1 = int(starts[b1]) if b1 < num_pages_total else total_patches
        n = s1 - s0
        local_starts = starts[b0:b1] - s0
        p_chunk = p_view[s0:s1]

        if xor_buf is None or xor_buf.shape[0] < n:
            xor_buf = np.empty((n, cols), dtype=p_view.dtype)
            cnt_buf = np.empty((n, cols), dtype=np.uint8)
            hd_buf = np.empty(n, dtype=hd_dtype)

        xb = xor_buf[:n]
        cb = cnt_buf[:n]
        hb = hd_buf[:n]
        sum_min_hd = np.zeros(b1 - b0, dtype=np.int64)

        for qi in range(num_queries):
            np.bitwise_xor(p_chunk, q_view[qi], out=xb)
            if _HAS_BITWISE_COUNT:
                np.bitwise_count(xb, out=cb)
            else:
                np.take(POPCOUNT_LUT, xb, out=cb)

            if cols == 2:
                # 128-dim (2 x uint64) fast path avoids generic axis-reduction overhead.
                np.add(cb[:, 0], cb[:, 1], out=hb)
            elif cols == 1:
                hb[:] = cb[:, 0]
            else:
                cb.sum(axis=1, dtype=hd_dtype, out=hb)

            sum_min_hd += np.minimum.reduceat(hb, local_starts)

        out[b0 - p0 : b1 - p0] = (base_score - 2 * sum_min_hd).astype(np.float32)

    return out


def score_pages_hamming(
    q_packed: np.ndarray,
    packed_all: np.ndarray,
    page_starts: np.ndarray,
    block_pages: int = DEFAULT_BLOCK_PAGES,
) -> np.ndarray:
    """Score all indexed pages using cache-blocked vectorized XOR + popcount.

    Returns a 1D `float32` score array of length `len(page_starts)` strictly equal to
    `sum_i max_j (dim - 2 * popcount(q_i ^ p_j))`.
    """
    num_pages = int(len(page_starts))
    if num_pages == 0 or q_packed.shape[0] == 0 or packed_all.shape[0] == 0:
        return np.zeros(num_pages, dtype=np.float32)

    q_arr = np.ascontiguousarray(q_packed, dtype=np.uint8)
    p_arr = np.ascontiguousarray(packed_all, dtype=np.uint8)
    starts = np.asarray(page_starts, dtype=np.int64)

    if _rust_core is not None and hasattr(_rust_core, "hamming_maxsim_batch"):
        return np.asarray(
            _rust_core.hamming_maxsim_batch(q_arr, p_arr, starts),
            dtype=np.float32,
        )

    workers = min(4, os.cpu_count() or 1)
    if num_pages < _PARALLEL_PAGE_THRESHOLD or workers <= 1:
        return _score_page_range(q_arr, p_arr, starts, 0, num_pages, block_pages)

    chunk = (num_pages + workers - 1) // workers
    ranges = [(i, min(i + chunk, num_pages)) for i in range(0, num_pages, chunk)]
    scores = np.empty(num_pages, dtype=np.float32)

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futures = [
            (p0, p1, pool.submit(_score_page_range, q_arr, p_arr, starts, p0, p1, block_pages))
            for p0, p1 in ranges
        ]
        for p0, p1, fut in futures:
            scores[p0:p1] = fut.result()

    return scores


def search_index(
    store: BinaryIndexStore,
    query_vectors: np.ndarray,
    top_k: int = 5,
) -> SearchResponse:
    """Run Hamming MaxSim across a `BinaryIndexStore` and return Top-K hits with 2D heatmaps."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    t0 = time.perf_counter()
    pages, packed_all, page_starts = store.load_contiguous_view()
    if not pages:
        return SearchResponse(
            hits=[],
            total_pages=0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    row_bytes = packed_all.shape[1]
    q_packed = _as_packed_query(query_vectors, row_bytes=row_bytes)
    scores = score_pages_hamming(q_packed, packed_all, page_starts)

    k = min(top_k, len(pages))
    if k < len(pages):
        cand_idx = np.argpartition(scores, -k)[-k:]
    else:
        cand_idx = np.arange(len(pages))

    # Deterministic tie-breaking by relative path and page number.
    ranked_idx = sorted(
        (int(i) for i in cand_idx),
        key=lambda idx: (-float(scores[idx]), pages[idx].rel_path, pages[idx].page_num),
    )

    total_patches = packed_all.shape[0]
    hits: list[SearchHit] = []
    for idx in ranked_idx:
        rec = pages[idx]
        start = int(page_starts[idx])
        end = int(page_starts[idx + 1]) if idx + 1 < len(pages) else total_patches
        page_packed = packed_all[start:end]
        patch_scores = compute_page_patch_scores(q_packed, page_packed, rec.grid_h, rec.grid_w)
        hits.append(SearchHit(page=rec, score=float(scores[idx]), patch_scores=patch_scores))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResponse(hits=hits, total_pages=len(pages), elapsed_ms=elapsed_ms)
