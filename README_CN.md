<div align="center">

# 🔎 visgrep

**当 `pdfgrep` 返回 `0 matches` 时 —— 像 `ripgrep` 一样丝滑的零 OCR 本地视觉 PDF / PPT 图表搜索 CLI。**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Index Footprint](https://img.shields.io/badge/1--bit%20Index-11.5KB%2Fpage-brightgreen.svg)](#架构概览)
[![Status](https://img.shields.io/badge/Status-Active%20Development-orange.svg)](#路线图)

[English](./README.md) | 简体中文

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

> **当前状态**：项目正处于 v0.1 早期架构与核心检索引擎开发中，欢迎 Star / Watch 追踪首个 PyPI 发布及配套纯 Apache-2.0 中英视觉小模型。

```bash
# 规划中的零安装 CLI 体验（v0.1.0 发布后）
uvx visgrep search ./reports "毛利率下滑柱状图" --preview

# 为本地 PDF/论文目录建立或增量更新 1-bit 视觉索引（~11.5KB/页）
uvx visgrep index ./papers --model joey-zhou/colqwen35-nano-zh-0.8b

# 检索扫描版中英双语合同并输出结构化 JSON 结果
uvx visgrep search ./contracts "违约金赔付比例条款" --top-k 5 --json

# 启动零依赖本地浏览器红金热力图交互预览台
uvx visgrep serve ./reports --port 8765
```

---

## 🎯 规划核心特性

- **零 OCR 原生视觉检索**：直接将 PDF/PPT 页面渲染为图像并编码为多向量视觉 Patch，柱状图、流程图、公章扫描件、公式与跨栏表格开箱即搜。
- **11.5 KB/页 极致 1-bit 压缩**：将浮点多向量二值打包，1,000 页复杂财报索引体积仅约 11.5 MB；结合位运算汉明距离（`XOR + popcount`），纯 CPU 笔记本也能亚秒级完成 MaxSim 精排。
- **纯 Apache-2.0 中英双语 `<2B` 配套小模型**：基于 Apache-2.0 原生多模态底座（`Qwen3.5-0.8B / 2B`）及配套开源蒸馏权重 `joey-zhou/colqwen35-nano-zh`，彻底补齐开源轻量视觉检索在中文图表上的精度短板且 100% 商用无忧。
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

## 🗺️ 路线图

- [x] **M0**：标准 PEP 621 Python 包骨架（`visgrep`）、CLI 契约与视觉检索架构规范
- [ ] **M1**：增量 PDF 页面渲染 + Apache-2.0 视觉编码器运行器 + 1-bit 二值索引（`11.5KB/页`）+ 快速汉明 MaxSim 检索
- [ ] **M2**：Patch 级相似度空间投影 + 零依赖本地 HTML/Canvas 红金热力图预览器（`visgrep serve` / `--preview`）
- [ ] **M3**：集成配套 Apache-2.0 双语模型 `joey-zhou/colqwen35-nano-zh`（0.8B / 2B）、可选 Rust 汉明检索加速扩展及免费 HuggingFace Space 在线体验页

---

## 📄 开源协议

[Apache License 2.0](./LICENSE) © 2026 JoeyZhou
