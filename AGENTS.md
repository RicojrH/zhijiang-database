# Workspace Directory Convention

本仓库用于维护与运行**枝江数据库**核心服务。为了保证 GitHub 仓库边界清晰、后续整体迁移无痛，所有 AI Agent 与本地工具必须严格遵守以下目录规范：

## 1. 核心架构目录（仅放数据库本体代码与运行资产）

以下目录属于数据库本体运行架构，**禁止**往其中堆放视频工程、临时分析脚本、运营报告、一次性导出物或日常排查产物：

- `backend/`、`frontend/`、`zhijiang_corpus/`、`config/`、`tests/`、`run.py`
- `scripts/`：仅保留与数据库运行、ASR 补录/融合、部署同步直接相关的核心脚本
- `data/`：仅保留核心运行数据库（`zhijiang_subtitles.db`、`site_metrics.db`）、`.session_secret`、`cache/` 与 `tmp_asr/` 运行日志

## 2. 非数据库本体统一目录：`workbench/`（已被 `.gitignore` 忽略）

今后凡是**不直接属于数据库运行架构**的内容——包括制作内容、数据分析、一次性导出、日常排查与备份——一律放入根目录下的 `workbench/`，按用途归类：

- `workbench/videos/`：宣传片、年度热词视频、动效工程（如 `promo_video/`、`hotwords_video_2026/`）
- `workbench/clips/`：直播切片视频、字幕文件、封面成品
- `workbench/reports/`：运营复盘、年度热词分析、数据报告及其配套的一次性统计/渲染脚本
- `workbench/exports/`：对外或私有数据导出（如 RAG 语料包）、导出脚本与审计记录
- `workbench/debug/`：日常排查脚本、服务器旧备份、临时抓包/对比样本与一次性验证文件

## 3. 可迁移性约束

- 在 `workbench/` 内新建脚本读取主库或缓存时，**禁止写死盘符或绝对路径**（如 `e:/antigravity/枝江数据库/...`）。
- 统一使用 `Path(__file__).resolve()` 相对定位到仓库根目录，确保整个项目文件夹复制到其他路径或设备后可直接运行。
