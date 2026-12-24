"""Zero-install HuggingFace Space demo for visgrep (Zero-OCR Visual PDF Search)."""

from __future__ import annotations

import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from visgrep.encoder import DEFAULT_MODEL_ID, LicenseViolationError, ModelAccessError, VisualEncoder
from visgrep.preview import focus_patch_scores, project_patch_heatmap
from visgrep.render import render_pdf_pages, render_single_page
from visgrep.search import compute_page_patch_scores, score_pages_hamming
from visgrep.store import pack_binary

try:
    import spaces  # HuggingFace ZeroGPU decorator (optional locally)

    _gpu_decorator = spaces.GPU
except ImportError:

    def _gpu_decorator(fn):  # type: ignore[misc]
        return fn


SAMPLE_DIR = Path(__file__).resolve().parent / "samples"
DEMO_MODEL_ID = DEFAULT_MODEL_ID
MAX_DEMO_PAGES = 20
DEMO_EXAMPLES = [
    [str(SAMPLE_DIR / "cn_gross_margin_report_scan.pdf"), "毛利率骤降柱状图", 3, 0.72],
    [str(SAMPLE_DIR / "en_system_architecture.pdf"), "system architecture diagram", 3, 0.72],
    [str(SAMPLE_DIR / "bilingual_financial_table.pdf"), "研发费用 R&D 多栏财务表", 3, 0.72],
]
_ENCODER: VisualEncoder | None = None


def _get_encoder() -> VisualEncoder:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = VisualEncoder(model_id=DEMO_MODEL_ID)
    return _ENCODER


def compose_red_gold_overlay(
    page_img: Image.Image,
    patch_scores: np.ndarray,
    opacity: float = 0.72,
) -> Image.Image:
    """Composite a focused red-gold bilinear heatmap onto a rendered PDF page."""
    base = page_img.convert("RGBA")
    w, h = base.size
    focused = focus_patch_scores(patch_scores)
    hm = project_patch_heatmap(focused, w, h)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask = hm > 0.12
    t = np.clip((hm - 0.12) / 0.88, 0.0, 1.0)

    r = np.where(t < 0.42, 165 + 75 * (t / 0.42), np.where(t < 0.78, 248, 255))
    g = np.where(
        t < 0.42,
        22 + 44 * (t / 0.42),
        np.where(t < 0.78, 66 + 114 * ((t - 0.42) / 0.36), 180 + 68 * ((t - 0.78) / 0.22)),
    )
    b = np.where(
        t < 0.42,
        24 + 8 * (t / 0.42),
        np.where(t < 0.78, 32 * (1.0 - (t - 0.42) / 0.36), 12 + 120 * ((t - 0.78) / 0.22)),
    )
    alpha = np.where(mask, np.clip(255.0 * np.power(t, 0.92) * opacity, 0, 255), 0)

    rgba[..., 0] = np.clip(r, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(g, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(b, 0, 255).astype(np.uint8)
    rgba[..., 3] = alpha.astype(np.uint8)

    overlay = Image.fromarray(rgba, mode="RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB")


@_gpu_decorator
def run_visual_search(
    pdf_file: str | None,
    query: str,
    top_k: int,
    opacity: float,
) -> tuple[list[tuple[Image.Image, str]], str]:
    if not pdf_file:
        return [], "Please upload a PDF file first."
    if not query.strip():
        return [], "Please enter a visual query in English or Chinese."

    pdf_path = Path(pdf_file)
    t0 = time.perf_counter()
    rendered = list(render_pdf_pages(pdf_path))[:MAX_DEMO_PAGES]
    if not rendered:
        return [], "No readable pages found in this PDF."

    try:
        encoder = _get_encoder()
        encoded = encoder.encode_images([p.image for p in rendered])
        packed_pages = [pack_binary(e.embeddings) for e in encoded]
        packed_all = np.vstack(packed_pages)
        starts = np.cumsum([0] + [p.shape[0] for p in packed_pages[:-1]], dtype=np.int64)

        q_vec = encoder.encode_query(query)
    except (LicenseViolationError, ModelAccessError) as exc:
        return [], f"Error: {exc}"
    q_packed = pack_binary(q_vec)

    t_search = time.perf_counter()
    scores = score_pages_hamming(q_packed, packed_all, starts)
    search_ms = (time.perf_counter() - t_search) * 1000.0
    total_s = time.perf_counter() - t0

    k = min(int(top_k), len(rendered))
    ranked = np.argsort(-scores)[:k]

    gallery: list[tuple[Image.Image, str]] = []
    for rank, idx in enumerate(ranked, start=1):
        i = int(idx)
        p_num = rendered[i].page_num
        patch_grid = compute_page_patch_scores(
            q_packed,
            packed_pages[i],
            encoded[i].grid_h,
            encoded[i].grid_w,
        )
        hi_res = render_single_page(pdf_path, p_num, max_side=1200)
        vis = compose_red_gold_overlay(hi_res, patch_grid, opacity=opacity)
        gallery.append((vis, f"#{rank} · Page {p_num} · MaxSim {scores[i]:.1f}"))

    kb_per_page = packed_all.nbytes / 1024.0 / len(rendered)
    summary = (
        f"Indexed **{len(rendered)} pages** into **{packed_all.nbytes / 1024:.1f} KB** "
        f"(**{kb_per_page:.1f} KB/page**, 32× smaller than FP32) · "
        f"Hamming MaxSim: **{search_ms:.2f} ms** · Total: {total_s:.2f}s"
    )
    return gallery, summary


def build_app() -> gr.Blocks:
    with gr.Blocks(title="visgrep — Zero-OCR Visual PDF Search", theme=gr.themes.Base()) as demo:
        gr.Markdown(
            """
            # 🔎 visgrep — Zero-OCR Visual PDF Search
            **Run locally with zero OCR and ~11.5 KB/page 1-bit binary indexing:**
            `uvx visgrep search ./reports "Q3 gross margin bar chart" --preview`

            [![GitHub](https://img.shields.io/badge/GitHub-joey--zhou%2Fvisgrep-181717?logo=github)](https://github.com/joey-zhou/visgrep)
            [![PyPI](https://img.shields.io/pypi/v/visgrep?color=blue)](https://pypi.org/project/visgrep/)
            [![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://github.com/joey-zhou/visgrep/blob/main/LICENSE)
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                pdf_in = gr.File(
                    label="Upload PDF (max 20 pages)", file_types=[".pdf"], type="filepath"
                )
                query_in = gr.Textbox(
                    label="Visual Query (EN / ZH)",
                    placeholder="e.g. 毛利率下滑柱状图 / system architecture diagram",
                )
                top_k = gr.Slider(1, 5, value=3, step=1, label="Top-K Pages")
                opacity = gr.Slider(0.2, 1.0, value=0.72, step=0.05, label="Heatmap Intensity")
                run_btn = gr.Button("Search Visually", variant="primary")
                status_md = gr.Markdown(
                    "Click one of the built-in samples below (no upload needed) or upload your PDF."
                )
            with gr.Column(scale=2):
                gallery_out = gr.Gallery(
                    label="Matched Pages with Red-Gold Visual Grounding",
                    columns=2,
                    height="auto",
                    object_fit="contain",
                )

        gr.Examples(
            label="One-Click Demo Samples (Zero Upload)",
            examples=DEMO_EXAMPLES,
            inputs=[pdf_in, query_in, top_k, opacity],
            outputs=[gallery_out, status_md],
            fn=run_visual_search,
            cache_examples=False,
            run_on_click=True,
            examples_per_page=3,
        )

        run_btn.click(
            fn=run_visual_search,
            inputs=[pdf_in, query_in, top_k, opacity],
            outputs=[gallery_out, status_md],
        )
    return demo


if __name__ == "__main__":
    build_app().launch()
