# Changelog

All notable changes to `visgrep` are documented in this file.

## [0.3.0] - 2027-01-01

### Added
- **Mixed multi-format visual indexing**: `visgrep index`, preview server, and MCP rendering now handle `.pdf` alongside standalone `.png`, `.jpg`, `.jpeg`, and `.webp` images (EXIF-aware, transparent alpha composited onto white background) inside a single unified 1-bit binary index.
- **`visgrep_crop_evidence` MCP tool**: Pure-stdlib stdio MCP server now exposes a 4th tool that locates top-matching red-gold heatmap bounding boxes, crops high-resolution local evidence PNGs (with optional full-page heatmap overlay PNGs) into `.visgrep/crops` (or a validated relative `output_dir`), and returns structured file paths and normalized/pixel coordinates.
- **`visgrep export-gallery` command**: Export search hits, pre-rendered red-gold heatmaps, and cropped evidence PNGs into a standalone, zero-backend static HTML/PNG folder ready for `file://`, GitHub Pages, or HuggingFace Static Spaces.

### Fixed
- **NaN / Inf & low-variance heatmap protection** (aligned with `colpali#434`): Sanitized non-finite values and zero-norm / float16-overflow vectors inside `l2_normalize` and `_project`, stabilized `normalize_patch_scores` with finite masking and float64 span scaling so blank/constant pages never emit `NaN` heatmaps or `NaN` bounding-box scores.

## [0.2.0] - 2026-12-24

### Added
- Default public Apache-2.0 model fallback (`Qwen/Qwen3.5-0.8B`) with actionable Hub HTTP 401/404 error diagnostics.
- Pure Python stdlib JSON-RPC 2.0 stdio MCP server (`visgrep mcp`) with `visgrep_search`, `visgrep_info`, and `visgrep_render_page`.
- Zero-upload demo sample PDFs in `spaces/hf-demo/samples/`.

## [0.1.0] - 2026-12-19

### Added
- Incremental PyPDFium2 renderer, 1-bit binary mmap index (`~11.5 KB/page`, 32x smaller than FP32), and vectorized CPU Hamming MaxSim search.
- Dark red-gold HTML5 Canvas heatmap preview workbench (`visgrep serve` / `--preview`).
- Optional Rust PyO3/Rayon SIMD accelerator (`crates/visgrep-core`) and 1-bit QAT distillation script (`training/train_colqwen35_qat.py`).
