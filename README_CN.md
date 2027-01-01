<div align="center">

# 🔎 visgrep

**当 `pdfgrep` 返回 `0 matches` 时 —— 像 `ripgrep` 一样丝滑的零 OCR 本地视觉 PDF / PPT 图表搜索 CLI。**

[![PyPI](https://img.shields.io/pypi/v/visgrep?color=blue)](https://pypi.org/project/visgrep/)
[![CI](https://github.com/joey-zhou/visgrep/actions/workflows/ci.yml/badge.svg)](https://github.com/joey-zhou/visgrep/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Index Footprint](https://img.shields.io/badge/1--bit%20Index-11.5KB%2Fpage-brightgreen.svg)](#架构概览)
[![Release](https://img.shields.io/github/v/release/joey-zhou/visgrep?color=orange)](https://github.com/joey-zhou/visgrep/releases)

[English](./README.md) | 简体中文

<br/>

<img src="./docs/demo.gif" alt="visgrep 演示：pdfgrep 0 命中 vs visgrep 毫秒级红金热力图预览台" width="920" />

*面对扫描版财报柱状图与论文架构图，当 `pdfgrep` 返回 `0 matches` 时，`visgrep` 零 OCR 毫秒级命中并在本地红金热力图工作台精准亮出目标页面。*

</div>

---

## ✨ 为什么需要 `visgrep`？

面对**纯扫描版合同、财报里的柱状图/折线图、学术论文架构图、多栏复杂表格和演示文稿（PPT）**，传统的 `pdfgrep` 与纯文本 OCR 检索经常直接返回 `0 matches` 或把图表数据彻底拆烂；而早期的视觉检索工具要么停更已久，要么依赖臃肿的云端/多卡 Web 服务。

| 工具方案 | 零 OCR 直搜扫描件/图表 | `ripgrep` 式单命令 CLI | 1-bit 极简索引（`11.5KB/页`） | 中英双语 `<2B` Apache-2.0 模型 | 原页红金热力图定位 |
|---|:---:|:---:|:---:|:---:|:---:|
| `pdfgrep` / `ripgrep` | ❌ *（扫描件与图表 0 命中）* | ✅ | 不适用 | 不适用 | ❌ |
| 传统 OCR + 向量 RAG | ⚠️ *（图表与复杂表极易失真）* | ❌ *（管线沉重）* | ❌ | ⚠️ | ❌ |
| 早期视觉检索 Web 框架 | ✅ | ❌ *（偏重型服务或已停更）* | ⚠️ | ❌ *（英文为主或非商用权重）* | ⚠️ |
| **`visgrep`** | **✅ 原生视觉块理解** | **✅ `uvx visgrep`** | **✅ 位运算汉明 MaxSim** | **✅ `colqwen35-nano-zh` (0.8B/2B)** | **✅ 秒弹红金高亮原页** |

**`visgrep`** 把视觉多向量文档检索浓缩进一条零配置 CLI 命令：在本地离线将整堆 PDF 页面压缩为每页仅 **~11.5 KB** 的 1-bit 二值索引，亚秒级搜出命中的图表或扫描页，并直接弹出零依赖本地浏览器预览页，用红金热力图精准标出匹配区域。

---

## 🚀 快速开始

> **当前状态（v0.3.0）**：支持 **PDF + PNG/JPG/JPEG/WebP 混合多格式视觉索引**，默认使用已公开 Apache-2.0 `Qwen/Qwen3.5-0.8B` 零参数开箱即跑；新增 `colpali#434` 同款 NaN/float16 热力图数值防护、纯标准库 MCP 局部证据裁剪工具 `visgrep_crop_evidence`，以及零后端静态展厅导出命令 `visgrep export-gallery`（可直接部署至 GitHub Pages 或 HuggingFace Static Space）。配套蒸馏小模型 `zzq980308/colqwen35-nano-zh-0.8b` 作为可选推荐模型将在后续发布。

```bash
# 通过 uvx 零安装直接运行（同一目录混合索引 PDF 与 PNG/JPG/WebP 截图）
uvx visgrep index ./reports

# 检索扫描 PDF 并直接弹出浏览器红金热力图预览
uvx visgrep search ./reports "毛利率下滑柱状图" --preview

# 检索扫描版中英双语合同并输出结构化 JSON 结果
uvx visgrep search ./contracts "违约金赔付比例条款" --top-k 5 --json

# 导出静态零后端 HTML + PNG 红金热力图展厅（可直接挂 GitHub Pages / HF Static Space）
uvx visgrep export-gallery ./reports "毛利率下滑柱状图" -o ./gallery --top-k 6

# 启动零依赖本地浏览器红金热力图交互预览台（支持 Heatmap / Split 分屏对比）
uvx visgrep serve ./reports --port 8765

# 启动纯标准库本地 stdio MCP Server 供 AI 编程助手调用
uvx visgrep mcp ./reports

# 查看本地 1-bit 索引占用体积与相对 FP32 的 32× 压缩比
uvx visgrep info ./reports
```

---

## 🤖 MCP Server（AI 编程助手接入）

`visgrep mcp <target>` 基于 **Python 纯标准库**实现轻量 JSON-RPC 2.0 `stdio` MCP Server（零新增重型依赖，模型按需懒加载），暴露 4 个工具：

- `visgrep_search` — 零 OCR 视觉检索，返回排序命中页与归一化热点区域边界框
- `visgrep_info` — 查看索引模型、页数、二进制体积与 FP32 压缩比
- `visgrep_render_page` — 将命中原页或已索引图片渲染为 base64 PNG 图片（`image/png`）供多模态 Agent 直接查看
- `visgrep_crop_evidence` — 自动定位命中页高响应红金热力图包围盒，裁剪高清局部证据 PNG（可选附带全页热力图叠加图）落盘并返回路径与相对坐标，省下视觉 Token

<details>
<summary><b>Claude Code</b></summary>

```bash
claude mcp add visgrep -- uvx visgrep mcp /path/to/reports
```

</details>

<details>
<summary><b>OpenCode</b>（<code>opencode.json</code>）</summary>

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
<summary><b>Cursor</b>（<code>.cursor/mcp.json</code>）</summary>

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
<summary><b>Hermes</b>（<code>~/.hermes/config.yaml</code>）</summary>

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

## 🎯 规划核心特性

- **零 OCR 原生视觉检索**：直接将 PDF/PPT 页面渲染为图像并编码为多向量视觉 Patch，柱状图、流程图、公章扫描件、公式与跨栏表格开箱即搜。
- **11.5 KB/页 极致 1-bit 压缩**：将浮点多向量二值打包，1,000 页复杂财报索引体积仅约 11.5 MB；结合位运算汉明距离（`XOR + popcount`），纯 CPU 笔记本也能亚秒级完成 MaxSim 精排。
- **纯 Apache-2.0 中英双语 `<2B` 配套小模型**：基于 Apache-2.0 原生多模态底座（`Qwen3.5-0.8B / 2B`）及配套开源蒸馏权重 `zzq980308/colqwen35-nano-zh`，彻底补齐开源轻量视觉检索在中文图表上的精度短板且 100% 商用无忧。
- **原页红金热力图高亮**：支持终端直出页码与得分，加 `--preview` 立即弹出本地高亮原页，将查询词与页面视觉 Patch 的相似度投影为红金热力图，一眼锁定目标图表。
- **100% 本地离线**：敏感财报、合同与内部 PPT 永不离开本机。

---

## 🏗️ 架构概览

```mermaid
flowchart LR
    A["本地 PDF / PPTX 目录"] -->|"PyPDFium2 页面渲染\n(零 OCR)"| B["视觉多向量编码器\n(Apache-2.0 <2B VLM)"]
    B -->|"1-bit 二值量化打包\n(~11.5 KB / 页)"| C["紧凑本地索引\n(.visgrep/index.bin + SQLite)"]
    Q["中英自然语言查询"] -->|"查询 Token 向量"| D["位运算汉明 MaxSim 打分\n(支持可选 Rust 加速扩展)"]
    C --> D
    D -->|"Top-K 页码 +\nPatch 级相似度矩阵"| E["CLI 终端结果 + 零依赖 HTML/Canvas\n原页红金热力图预览"]
```

完整 1-bit 二值存储结构、汉明 MaxSim 评分公式与热力图投影设计请参阅 [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)。

---

## ⚡ 实测性能基准

测试条件：标准桌面 CPU（128 维 1-bit 量化，720 patches/页，16 个查询 Token）与 RTX 2080Ti（Turing `sm_75` 自动回退 `float16 + sdpa`）：

| 实测指标 | 纯 Python 版（`visgrep`） | 挂载可选 Rust 核心（`crates/visgrep-core`） |
|---|---:|---:|
| 每页索引体积（`~720 patches × 128d`） | **10.7 – 11.5 KB/页** *（相对 FP32 压缩 32×）* | **10.7 – 11.5 KB/页** *（索引格式完全一致）* |
| **1,000 页** 纯 CPU 精确汉明 MaxSim（72 万 Patch） | **29.1 ms** | **1.74 ms** *（对比单线程 NumPy 提速 41.8×）* |
| **10,000 页** 纯 CPU 精确汉明 MaxSim（720 万 Patch） | ~290 ms | **13.37 ms** |
| 索引编码峰值显存（`Qwen/Qwen3.5-0.8B`，`bs=2`） | **1.80 GB** *（2080Ti `sm_75` FP16 + SDPA）* | **1.80 GB** |

可选启用 Rust 原生加速核（零代码改动，安装后 `visgrep` 自动无感启用）：

```bash
maturin develop --release -m crates/visgrep-core/Cargo.toml
```

---

## 🗺️ 路线图

- [x] **M0**：标准 PEP 621 Python 包骨架（`visgrep`）、CLI 契约与视觉检索架构规范
- [x] **M1**：增量 PDF 页面渲染 + Apache-2.0 视觉编码器运行器 + 1-bit 二值索引（`~11KB/页`，32× 压缩）+ 快速汉明 MaxSim 检索（纯 CPU 1,000 页约 `29.1 ms`）
- [x] **M2**：聚焦式 Patch 相似度投影 + 零依赖本地 HTML5 Canvas 暗黑红金热力图预览工作台（支持缩略图导航、`Heatmap / Split / Original` 分屏对比、`visgrep serve` / `--preview`）
- [x] **M3（核心扩展与工具链）**：可选 Rust PyO3/Rayon SIMD 加速核（`crates/visgrep-core`，**1,000 页 1.74 ms / 10,000 页 13.37 ms**）、纯 Apache-2.0 1-bit QAT 蒸馏训练脚本（`training/train_colqwen35_qat.py`）、免费 HuggingFace Space 零安装体验页工程（`spaces/hf-demo/`）与 README 首屏 16 秒高清对比 GIF
- [x] **v0.3.0**：对齐 `colpali#434` 的 NaN/float16 热力图数值防护、PDF + PNG/JPG/JPEG/WebP 混合索引、`visgrep_crop_evidence` MCP 证据裁剪工具与 `visgrep export-gallery` 静态零后端展厅导出
- [ ] **M3（云端蒸馏与托管）**：在 Colab 上完成纯 Apache-2.0 中英双语小模型 `zzq980308/colqwen35-nano-zh`（0.8B / 2B）蒸馏发布与在线 HF Space 托管上线

---

## 📄 开源协议

[Apache License 2.0](./LICENSE) © 2026 JoeyZhou
