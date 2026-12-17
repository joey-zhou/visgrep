# visgrep Architecture

## 1. Design Principles

1. **`ripgrep`-Class Simplicity for Visual Documents**: Zero external databases (no Qdrant/Docker required for local CLI use). Indexing stores a compact binary file + SQLite metadata directly inside `.visgrep/` next to the user's documents.
2. **Ultra-Compact 1-bit Binary Footprint (`~11.5 KB/page`)**: Multi-vector late interaction (ColBERT/ColVision style) produces hundreds of 128-dim patch vectors per page. Packing each 128-dim vector into 16 bytes (sign-bit quantization) shrinks storage by 32× compared to FP32 while preserving >95% retrieval quality when paired with quantization-aware distilled weights.
3. **Strict Commercial-Safe Licensing**: Every default model and dependency must be permissively licensed (Apache-2.0 / MIT / BSD). Non-commercial research-only checkpoints are excluded by design.
4. **Hardware-Adaptive Local Inference**: Runs smoothly on consumer GPUs (including Turing/Ampere/Ada/Blackwell cards with automatic FP16/BF16/SDPA fallback), Apple Silicon MPS, and CPU-only laptops (quantized ONNX / GGUF path).

---

## 2. End-to-End Pipeline

```mermaid
flowchart TD
    subgraph Indexing ["1. Incremental Local Indexing (visgrep index)"]
        I1["File Discovery + SHA-256 Change Detection"] --> I2["PyPDFium2 Fast Rasterizer\n(Fixed Patch Budget per Page)"]
        I2 --> I3["Apache-2.0 <2B Visual Encoder\n(colqwen35-nano-zh 0.8B / 2B)"]
        I3 --> I4["L2 Normalize -> 1-bit Sign Packing\n(uint8 bitset: ~11.5 KB / page)"]
        I4 --> I5[".visgrep/index.bin + meta.sqlite"]
    end

    subgraph Querying ["2. Sub-Second Local Search (visgrep search)"]
        Q1["Natural Language Query (EN / ZH)"] --> Q2["Query Token Encoder\n(FP16 / Int8 Embeddings)"]
        Q2 --> Q3["Stage 1: Bitwise Hamming MaxSim\n(XOR + popcount over 1-bit packed pages)"]
        I5 --> Q3
        Q3 --> Q4["Stage 2: Optional Top-20 Patch Rerank\n& 2D Grid Similarity Extraction"]
    end

    subgraph Preview ["3. Visual Grounding Preview (visgrep serve / --preview)"]
        Q4 --> P1["Zero-Dep Local Loopback Server\n(127.0.0.1 ephemeral port)"]
        P1 --> P2["HTML5 Canvas Compositor\n(Original PDF Page + Bilinear Red-Gold Heatmap)"]
    end
```

---

## 3. Core Subsystems

### 3.1 Page Rasterization & Patch Budget (`src/visgrep/render.py`)
- Uses `pypdfium2` (Apache-2.0, zero external Poppler binary required) for fast cross-platform PDF rasterization.
- Caps page resolution to a deterministic visual patch budget (e.g., ~720 patches/page at 128-dim = `720 × 16 B ≈ 11.5 KB/page`) so memory and latency remain predictable across dense scanned pages and wide slides.

### 3.2 1-bit Binary Multi-Vector Store (`src/visgrep/store.py`)
- **Binary Layout**: Memory-mapped (`mmap`) contiguous `uint8` array of shape `[total_pages, num_patches, dim / 8]` paired with a lightweight SQLite table recording `(file_path, file_sha256, page_num, grid_h, grid_w, offset)`.
- **Incremental Updates**: Only re-encodes new or modified PDFs; deleted files are logically compacted without rebuilding the entire index.

### 3.3 Bitwise Hamming MaxSim Scoring (`src/visgrep/search.py`)
- Standard MaxSim computes $\sum_{i \in Q} \max_{j \in P} \langle q_i, p_j \rangle$.
- On 1-bit packed vectors, each inner product reduces to `dim - 2 * popcount(q_bin XOR p_bin)` — computed via vectorized NumPy lookup tables in pure Python or accelerated further by an optional Rust PyO3 SIMD kernel (`visgrep-core`, M3).

### 3.4 Red-Gold Patch Heatmap Projection (`src/visgrep/preview.py`)
- For each returned Top-K page, maps the per-patch maximum similarity scores back onto the page's `(grid_h, grid_w)` visual grid.
- Serves a self-contained zero-build HTML5 Canvas viewer on `127.0.0.1` that upsamples the patch grid with smooth bilinear interpolation and overlays a dark-contrast red-gold heatmap directly over the rendered PDF page, with clickable page switching and matched-score indicators.

---

## 4. Planned Directory Structure

```text
visgrep/
├── src/
│   └── visgrep/
│       ├── __init__.py       # Package version & public API
│       ├── cli.py            # CLI entrypoint (index / search / serve / info)
│       ├── render.py         # PyPDFium2 zero-Poppler page rasterizer
│       ├── encoder.py        # Apache-2.0 <2B visual multi-vector encoder wrapper
│       ├── store.py          # 1-bit mmap binary index + SQLite metadata
│       ├── search.py         # Bitwise Hamming MaxSim scorer & patch attribution
│       └── preview.py        # Zero-dep loopback server + HTML/Canvas heatmap UI
├── tests/
├── docs/
│   └── ARCHITECTURE.md
├── pyproject.toml
└── LICENSE
```
