<div align="center">

# 🔎 visgrep

**Zero-OCR local visual grep for scanned PDFs, financial charts & slides — when `pdfgrep` returns 0 matches.**

[![PyPI](https://img.shields.io/pypi/v/visgrep?color=blue)](https://pypi.org/project/visgrep/)
[![CI](https://github.com/joey-zhou/visgrep/actions/workflows/ci.yml/badge.svg)](https://github.com/joey-zhou/visgrep/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Index Footprint](https://img.shields.io/badge/1--bit%20Index-11.5KB%2Fpage-brightgreen.svg)](#architecture)
[![Release](https://img.shields.io/github/v/release/joey-zhou/visgrep?color=orange)](https://github.com/joey-zhou/visgrep/releases)

English | [简体中文](./README_CN.md)

<br/>

<img src="./docs/demo.gif" alt="visgrep demo: pdfgrep 0 matches vs visgrep visual red-gold heatmap workbench" width="920" />

*When `pdfgrep` returns `0 matches` on scanned financial charts and academic figures, `visgrep` finds the exact page in milliseconds and illuminates the matching visual region offline.*

</div>

---

## ✨ Why `visgrep`?

Traditional PDF search tools (`pdfgrep`, OCR pipelines) break on **scanned contracts, embedded financial bar charts, multi-column academic figures, slide decks, and dense Chinese/English tables**. Existing visual retrieval wrappers (`byaldi`, heavy web API stacks) either went unmaintained or require multi-gigabyte cloud/GPU servers.

| Tool | Zero-OCR Charts & Scans | `ripgrep`-Style Local CLI | Compact 1-bit Index (`11.5KB/page`) | Bilingual EN/ZH `<2B` Apache-2.0 Model | Patch-Level Visual Heatmap |
|---|:---:|:---:|:---:|:---:|:---:|
| `pdfgrep` / `ripgrep` | ❌ *(0 matches on scans & charts)* | ✅ | N/A | N/A | ❌ |
| Classic OCR + Vector RAG | ⚠️ *(charts & complex tables break)* | ❌ *(heavy pipeline)* | ❌ | ⚠️ | ❌ |
| Legacy ColVision Web Stacks | ✅ | ❌ *(API server / unmaintained)* | ⚠️ | ❌ *(EN-heavy or non-commercial weights)* | ⚠️ |
| **`visgrep`** | **✅ Native Visual Patches** | **✅ `uvx visgrep`** | **✅ Bitwise Hamming MaxSim** | **✅ `colqwen35-nano-zh` (0.8B / 2B)** | **✅ Instant Red-Gold Overlay** |

**`visgrep`** brings `ripgrep` simplicity to visual document retrieval: point it at a local folder of PDFs or slide decks, pack page embeddings into a tiny **1-bit binary index (~11.5 KB per page)**, and search charts, diagrams, or scanned pages completely offline — with an instant browser preview that highlights the exact matching chart region in a red-gold attention heatmap.

---

## 🚀 Quick Start

> **Status (v0.3.0):** Zero-config mixed indexing for PDFs & images (`.pdf`, `.png`, `.jpg`, `.jpeg`, `.webp`) with public Apache-2.0 `Qwen/Qwen3.5-0.8B` (default), NaN-safe heatmaps, 1-bit Hamming MaxSim search, local red-gold heatmap workbench, pure-stdlib stdio MCP server with `visgrep_crop_evidence`, and zero-backend static gallery export (`visgrep export-gallery`). Companion distilled weights `zzq980308/colqwen35-nano-zh-0.8b` (optional) are coming soon.

```bash
# Zero-setup CLI via uvx (indexes PDFs + PNG/JPG/WebP screenshots in one unified index)
uvx visgrep index ./reports

# Visual search with instant browser red-gold heatmap preview
uvx visgrep search ./reports "Q3 gross margin drop bar chart" --preview

# Search scanned bilingual PDFs and output structured JSON hits
uvx visgrep search ./contracts "违约金赔付比例条款" --top-k 5 --json

# Export hits + red-gold heatmaps as a static HTML/PNG gallery (GitHub Pages / HF Static Space)
uvx visgrep export-gallery ./reports "Q3 gross margin bar chart" -o ./gallery --top-k 6

# Launch the zero-dependency interactive heatmap workbench
uvx visgrep serve ./reports --port 8765

# Start the zero-dependency stdio MCP server for AI coding agents
uvx visgrep mcp ./reports

# Inspect 1-bit index footprint and FP32 compression ratio
uvx visgrep info ./reports
```

---

## 🤖 MCP Server (AI Agent Integration)

`visgrep mcp <target>` runs a lightweight, **pure Python stdlib** JSON-RPC 2.0 MCP server over `stdio` exposing four tools:

- `visgrep_search` — zero-OCR visual search returning ranked hits + normalized hot-region bounding boxes
- `visgrep_info` — index model, page count, binary footprint, and compression ratio
- `visgrep_render_page` — renders a matched PDF page or indexed image as a base64 PNG image (`image/png`) for multimodal inspection
- `visgrep_crop_evidence` — locates the top red-gold heatmap bounding box for a query, saves a high-res cropped evidence PNG (and optional heatmap overlay PNG) to disk, and returns structured paths + relative coordinates to save vision tokens

<details>
<summary><b>Claude Code</b></summary>

```bash
claude mcp add visgrep -- uvx visgrep mcp /path/to/reports
```

</details>

<details>
<summary><b>OpenCode</b> (<code>opencode.json</code>)</summary>

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "visgrep": {
        "type": "local",
        "command": ["uvx", "visgrep", "mcp", "/path/to/reports"]
      }
    }
  }
}
```

</details>

<details>
<summary><b>Cursor</b> (<code>.cursor/mcp.json</code>)</summary>

```json
{
  "mcpServers": {
    "visgrep": {
      "command": "uvx",
      "args": ["visgrep", "mcp", "/path/to/reports"]
    }
  }
}
```

</details>

<details>
<summary><b>Hermes</b> (<code>~/.hermes/config.yaml</code>)</summary>

```yaml
mcp_servers:
  visgrep:
    command: "uvx"
    args:
      - "visgrep"
      - "mcp"
      - "/path/to/reports"
```

</details>

---

## 🎯 Planned Features

- **Zero-OCR Visual Understanding**: Directly embeds rendered PDF/PPT page images into late-interaction multi-vector patches — charts, tables, stamps, formulas, and scans work out of the box.
- **11.5 KB/Page 1-bit Binary Index**: Bit-packed binary quantization turns 1,000 pages into ~11.5 MB on disk, enabling sub-second Hamming (`XOR + popcount`) MaxSim scoring even on CPU laptops.
- **Commercial-Safe Bilingual `<2B` Companion Model**: Powered by Apache-2.0 visual encoders (`Qwen3.5-0.8B` / `2B` & companion distilled weights `zzq980308/colqwen35-nano-zh`) — strong on both English and dense Chinese charts/tables with zero non-commercial license traps.
- **Red-Gold Visual Patch Heatmap**: Click any CLI hit or open `--preview` to see the exact PDF page with a crisp red-gold similarity heatmap illuminating the matching bar chart, table cell, or diagram.
- **100% Offline & Private**: Financial reports, legal contracts, and proprietary slides never leave your machine.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["Local PDF / PPTX Folder"] -->|"PyPDFium2 Page Render\n(Zero OCR)"| B["Visual Multi-Vector Encoder\n(Apache-2.0 <2B VLM)"]
    B -->|"1-bit Binary Quantization\n(~11.5 KB / page)"| C["Compact Local Index\n(.visgrep/index.bin + SQLite)"]
    Q["User Natural Language Query\n(EN / ZH)"] -->|"Query Token Embeddings"| D["Bitwise Hamming MaxSim\n(Optional Rust Native Accelerator)"]
    C --> D
    D -->|"Top-K Ranked Pages +\nPer-Patch Similarity Grid"| E["CLI Results + Zero-Dep HTML/Canvas\nRed-Gold Heatmap Preview"]
```

See [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) for the full 1-bit bit-packing layout, MaxSim scoring math, and heatmap projection pipeline.

---

## ⚡ Benchmarks (Measured)

Measured on a standard desktop CPU (128-dim 1-bit packed vectors, 720 patches/page, 16 query tokens) and RTX 2080Ti (`sm_75`, automatic `float16 + sdpa` fallback):

| Metric | Pure Python (`visgrep`) | With Optional Rust Core (`crates/visgrep-core`) |
|---|---:|---:|
| Index size per page (`~720 patches × 128d`) | **10.7 – 11.5 KB/page** *(32× vs FP32)* | **10.7 – 11.5 KB/page** *(exact same index)* |
| **1,000 pages** exact CPU Hamming MaxSim (720K patches) | **29.1 ms** | **1.74 ms** *(41.8× vs 1T NumPy)* |
| **10,000 pages** exact CPU Hamming MaxSim (7.2M patches) | ~290 ms | **13.37 ms** |
| Peak GPU VRAM during indexing (`Qwen/Qwen3.5-0.8B`, `bs=2`) | **1.80 GB** *(Turing `sm_75` FP16 + SDPA)* | **1.80 GB** |

Optional Rust native acceleration (zero code changes; `visgrep` auto-detects `visgrep_core` when installed):

```bash
maturin develop --release -m crates/visgrep-core/Cargo.toml
```

---

## 🗺️ Roadmap

- [x] **M0**: PEP 621 Python package scaffold (`visgrep`), CLI contract, and visual retrieval architecture specification
- [x] **M1**: Incremental PDF page renderer + Apache-2.0 visual encoder runner + 1-bit binary index (`~11KB/page`, 32× vs FP32) + fast Hamming MaxSim search (`29.1 ms` / 1,000 pages on CPU)
- [x] **M2**: Focused patch-level similarity projection + zero-dependency local HTML5 Canvas red-gold heatmap workbench (`Heatmap / Split / Original`, thumbnail hits, `visgrep serve` / `--preview`)
- [x] **M3 (Core & Tooling)**: Optional Rust PyO3/Rayon SIMD accelerator (`crates/visgrep-core`, **1.74 ms / 1K pages**, **13.37 ms / 10K pages**), 1-bit QAT distillation trainer (`training/train_colqwen35_qat.py`), HuggingFace Space demo app (`spaces/hf-demo/`), and README hero demo GIF
- [x] **v0.3.0**: NaN/float16 heatmap stability guard (`colpali#434`), mixed PDF + PNG/JPG/JPEG/WebP indexing, `visgrep_crop_evidence` MCP tool, and `visgrep export-gallery` static zero-backend gallery export
- [ ] **M3 (Cloud Weights)**: Publish distilled Apache-2.0 bilingual weights `zzq980308/colqwen35-nano-zh` (0.8B / 2B) and hosted HuggingFace Space live instance

---

## 📄 License

[Apache License 2.0](./LICENSE) © 2026 JoeyZhou
