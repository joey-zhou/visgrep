"""Tests for PyPDFium2 rendering, SHA-256 incremental detection, mmap readback, and compaction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visgrep.render import (
    DEFAULT_PATCH_BUDGET,
    DEFAULT_PATCH_STRIDE,
    compute_target_size,
    discover_documents,
    discover_pdfs,
    plan_incremental_changes,
    render_document_pages,
    render_pdf_pages,
    render_single_page,
)
from visgrep.search import search_index
from visgrep.store import BinaryIndexStore, pack_binary


def _make_pdf(
    path: Path, colors: list[tuple[int, int, int]], size: tuple[int, int] = (595, 842)
) -> None:
    pages = [Image.new("RGB", size, color=c) for c in colors]
    pages[0].save(path, "PDF", save_all=True, append_images=pages[1:])


def test_render_pdf_pages_respects_patch_budget() -> None:
    pixel_w, pixel_h, grid_h, grid_w = compute_target_size(595.0, 842.0)
    assert grid_h * grid_w <= DEFAULT_PATCH_BUDGET
    assert grid_h * grid_w >= int(DEFAULT_PATCH_BUDGET * 0.90)
    assert pixel_w == grid_w * DEFAULT_PATCH_STRIDE
    assert pixel_h == grid_h * DEFAULT_PATCH_STRIDE


def test_pypdfium2_renders_multipage_pdf_without_poppler(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _make_pdf(pdf_path, [(240, 240, 240), (200, 40, 40), (30, 80, 180)], size=(1280, 720))

    rendered = list(render_pdf_pages(pdf_path, patch_budget=720))
    assert len(rendered) == 3
    for idx, page in enumerate(rendered, start=1):
        assert page.page_num == idx
        assert page.grid_h * page.grid_w <= 720
        assert page.image.size == (
            page.grid_w * DEFAULT_PATCH_STRIDE,
            page.grid_h * DEFAULT_PATCH_STRIDE,
        )
        assert page.image.mode == "RGB"


def test_incremental_store_mmap_readback_and_compaction(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    pdf_a = docs_dir / "a.pdf"
    pdf_b = docs_dir / "sub" / "b.pdf"
    pdf_b.parent.mkdir()
    _make_pdf(pdf_a, [(255, 255, 255), (200, 200, 200)])
    _make_pdf(pdf_b, [(120, 120, 120)])

    rng = np.random.default_rng(123)
    vec_a1 = pack_binary(rng.standard_normal((720, 128), dtype=np.float32))
    vec_a2 = pack_binary(rng.standard_normal((720, 128), dtype=np.float32))
    vec_b1 = pack_binary(rng.standard_normal((700, 128), dtype=np.float32))

    root, discovered = discover_pdfs(docs_dir)
    assert len(discovered) == 2

    with BinaryIndexStore(root).open(create=True) as store:
        store.set_meta(model_id="zzq980308/colqwen35-nano-zh-0.8b", dim=128, patch_budget=720)
        plan1 = plan_incremental_changes(root, discovered, store.indexed_files())
        assert len(plan1.added) == 2
        assert not plan1.modified and not plan1.deleted

        by_rel = {e.rel_path: e for e in plan1.added}
        store.upsert_file_pages(
            "a.pdf", by_rel["a.pdf"].sha256, [(1, 30, 24, vec_a1), (2, 30, 24, vec_a2)]
        )
        store.upsert_file_pages("sub/b.pdf", by_rel["sub/b.pdf"].sha256, [(1, 20, 35, vec_b1)])

        stats = store.stats()
        assert stats.num_files == 2
        assert stats.num_pages == 3
        assert stats.binary_bytes == (720 + 720 + 700) * 16
        assert stats.bytes_per_page <= 11520.0
        assert abs(stats.compression_ratio - 32.0) < 0.01

        # Verify zero-copy mmap readback matches original packed bits byte-for-byte.
        pages = store.list_active_pages()
        assert np.array_equal(store.read_page_packed(pages[0]), vec_a1)
        assert np.array_equal(store.read_page_packed(pages[1]), vec_a2)
        assert np.array_equal(store.read_page_packed(pages[2]), vec_b1)
        # Drop views and modify/delete files to exercise incremental plan + compaction.
        store.release_mmap()

        _make_pdf(pdf_a, [(10, 10, 10)])  # Modified content (now 1 page)
        pdf_b.unlink()  # Deleted file
        _, discovered2 = discover_pdfs(docs_dir)
        plan2 = plan_incremental_changes(root, discovered2, store.indexed_files())
        assert [e.rel_path for e in plan2.modified] == ["a.pdf"]
        assert plan2.deleted == ["sub/b.pdf"]
        assert not plan2.added and not plan2.unchanged

        vec_a1_new = pack_binary(rng.standard_normal((720, 128), dtype=np.float32))
        store.mark_file_deleted("sub/b.pdf")
        store.upsert_file_pages("a.pdf", plan2.modified[0].sha256, [(1, 30, 24, vec_a1_new)])
        reclaimed = store.compact()
        assert reclaimed == (720 + 720 + 700) * 16

        stats_after = store.stats()
        assert stats_after.num_files == 1
        assert stats_after.num_pages == 1
        assert stats_after.dead_bytes == 0
        assert stats_after.binary_bytes == 720 * 16

        # Querying with a patch from the updated page must achieve maximal score.
        q_packed = vec_a1_new[:4].copy()
        res = search_index(store, q_packed, top_k=5)
        assert len(res.hits) == 1
        assert res.hits[0].page.rel_path == "a.pdf"
        assert res.hits[0].score == 4 * 128.0


def test_mixed_pdf_and_image_discovery_rendering_and_index(tmp_path: Path) -> None:
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    _make_pdf(mixed / "deck.pdf", [(240, 240, 240), (220, 220, 220)])
    # Transparent PNG must composite onto white background instead of turning black.
    rgba = Image.new("RGBA", (640, 360), color=(0, 0, 0, 0))
    rgba.save(mixed / "arch.PNG")
    Image.new("RGB", (800, 600), color=(20, 90, 180)).save(mixed / "chart.jpg", "JPEG")
    Image.new("RGB", (500, 400), color=(180, 50, 50)).save(mixed / "table.jpeg", "JPEG")
    Image.new("RGB", (600, 400), color=(40, 160, 80)).save(mixed / "slide.webp", "WEBP")
    (mixed / "notes.txt").write_text("ignore me", encoding="utf-8")
    (mixed / ".git").mkdir()
    Image.new("RGB", (100, 100), color=(0, 0, 0)).save(mixed / ".git" / "skip.png")

    root, docs = discover_documents(mixed)
    rels = [p.relative_to(root).as_posix() for p in docs]
    assert rels == ["arch.PNG", "chart.jpg", "deck.pdf", "slide.webp", "table.jpeg"]

    # Legacy PDF-only API stays strictly PDF-only.
    _, pdfs = discover_pdfs(mixed)
    assert [p.name for p in pdfs] == ["deck.pdf"]

    # Single-image discovery and rendering bounds.
    _, single = discover_documents(mixed / "chart.jpg")
    assert len(single) == 1
    rendered_img = list(render_document_pages(mixed / "arch.PNG", patch_budget=720))
    assert len(rendered_img) == 1 and rendered_img[0].page_num == 1
    assert rendered_img[0].image.mode == "RGB"
    assert rendered_img[0].image.getpixel((0, 0)) == (255, 255, 255)
    assert rendered_img[0].grid_h * rendered_img[0].grid_w <= 720

    with pytest.raises(IndexError):
        render_single_page(mixed / "chart.jpg", page_num=2)

    # Mixed PDF + images share one 1-bit index seamlessly.
    rng = np.random.default_rng(77)
    with BinaryIndexStore(root).open(create=True) as store:
        store.set_meta(model_id="Qwen/Qwen3.5-0.8B", dim=128, patch_budget=720)
        plan = plan_incremental_changes(root, docs, store.indexed_files())
        assert len(plan.added) == 5
        vec_chart = pack_binary(rng.standard_normal((16, 128), dtype=np.float32))
        for entry in plan.added:
            vec = (
                vec_chart
                if entry.rel_path == "chart.jpg"
                else pack_binary(rng.standard_normal((16, 128), dtype=np.float32))
            )
            store.upsert_file_pages(entry.rel_path, entry.sha256, [(1, 4, 4, vec)])

        res = search_index(store, vec_chart[:3], top_k=2)
        assert res.hits[0].page.rel_path == "chart.jpg"
        assert res.hits[0].score == 3 * 128.0
