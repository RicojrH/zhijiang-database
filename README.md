# 枝江数据库

面向二创剪辑师与粉丝的 **A-SOUL / 小心思** 直播回放字幕语料库与毫秒级全文检索系统，覆盖 **嘉然、贝拉、乃琳、向晚、心宜、思诺** `2020-12` 至今的直播回放。

- **在线检索站**：https://zjdb.mprlzy.top（日常查台词、找切片强烈推荐直接用线上站）
- **作者**：B 站 [`@没品人类之一`](https://space.bilibili.com/396896138)
- **部署教程**：[DEPLOY.md](DEPLOY.md) · **更新记录**：[CHANGELOG.md](CHANGELOG.md) · **协议**：[MIT License](LICENSE)

| 指标 | 当前规模 |
| :--- | :--- |
| 收录覆盖 | **3,210+ 场 / 4,060+ 有效分 P**，累计 **583 万+ 条**精修字幕（`2020-12` 至今持续更新） |
| 字幕与声纹 | 全库完成 **Qwen3-ASR v2 + B 站官方 AI 字幕互补融合** 与 **100% 声纹发言人标注** |
| 专名与歌词 | **1,179 条**分级纠错规则 / **493 组**同音模糊词表 + **38 首**枝江原创曲官方歌词对齐 |
| 检索性能 | SQLite WAL + FTS5，583 万条语料实测查询 **100~190 ms**，首页统计 **< 5 ms** |

> **一句话说明（关于复刻与数据库下载）**
> - 本仓库开源完整源码、Schema、纠错词表与部署脚本，**暂不提供 SQLite 库文件直链下载**；如有二创工具、数据分析、学术研究或 RAG 等正当非商业需求，欢迎私信或提 Issue 聊聊用途（见文末说明）。
> - 若自行复刻时**仅抓取 B 站原始 AI 字幕**，断句碎裂、错字与 BGM 幻觉会明显多于线上站；接近线上精度需配合 GPU 运行 Qwen3-ASR 补录与互补融合。

---

## 核心特性

- **面向剪辑与查梗的检索体验（`frontend/`）**
  纯静态零构建，适配桌面双栏工作台与手机底部抽屉；支持按直播间、声纹发言人、场次场景、日期、BV 号与同音/别称（含中英无空格连写、中阿数字与间隔英文字母召回）组合筛选，提供前后 25 秒上下文、「查本场」、单场时间轴总览（支持整场浏览及与卡片视图的双向高亮跳转）、秒级空降 B 站、桌面批量勾选导出 CSV、高清台词分享卡片与 30 秒新手引导。
- **Qwen3-ASR v2 + 官方字幕互补融合（`asr_backfill.py` / `subtitle_fusion.py`）**
  以 Qwen3-ASR v2（ForcedAligner 字级对齐）作为口语主轨，自动过滤官方 BGM/外语与脏词空耳幻觉、保留真实中文/中英混唱段并补回漏句；支持 Windows 下零 C 盘占用的 **WSL2 + vLLM 显存接力推理（12GB 卡实测 ~190–208x 实时）**，并自动复检覆盖过往无字幕或旧版 ASR 分 P。
- **跨时期双模型声纹识别（`voiceprint.py`）**
  融合 **CAM++ (192d) + WeSpeaker (256d)** 448 维特征，按在籍日期与团/场次边界收窄候选，自动区分单人、合唱/换人与电影/游戏原声；支持融合继承与断点续跑。
- **专名纠错、原创歌词对齐与自动质检闭环（`normalizer.py` / `lyric_corrector.py` / `quality_audit.py`）**
  分级规则支持主播白名单、生效时间窗与前后瞻零误伤护栏；入库时自动对齐 38 首官方原创曲歌词，并用同音碰撞雷达排查新错字、自动折叠刷屏碎片与重叠残片，同时永久锁定保护人工精校字幕。
- **公网反爬隔离与本地一站式运维台（`backend/`）**
  云端 `public_app` 仅暴露检索接口与受限点击反馈（内置会话签名、三窗口限流、防拖库预算与可信代理校验）；本地 `local_app` 在 `/debug` 提供抓取入库、换源重定向、反馈核查、行内改字、热词统计、公告发布、GPU 融合与声纹控制一站式操作。
- **SQLite WAL 零停服增量热同步（`sync_delta.py`）**
  通过 `sync-manifest` 仅打包上传变动分 P（通常几百 KB ~ 几 MB），云端热合并并增量更新 FTS5，支持独立热更新场景标签、声纹标注与纯代码/公告发布。

---

## 快速开始

```powershell
# 1. 创建虚拟环境并安装核心依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 初始化数据库并扫码登录 B 站（抓取官方 AI 字幕需要登录态）
python run.py init-db
python run.py login

# 3. 抓取直播回放字幕（默认直连 6 位成员回放合集，--limit 0 为全量）
python run.py ingest-up all --limit 5
# 或按指定 BV 号抓取
python run.py ingest-bvid BV1xx411c7mD

# 4. 执行专名纠错、原创歌词对齐、场景初筛与索引优化
python run.py normalize-corpus
python run.py correct-lyrics --all-parts --workers 8
python run.py tag-scenes --only-unknown
python run.py optimize-db

# 5. 启动本地服务（前端 / · 本地运维台 /debug · API 文档 /docs）
python run.py serve
```

> 本地日常运维（登录、抓新、官方字幕复检、场次换源、反馈核查、ASR 融合、声纹标注、公告与一键上云）均可直接在 `http://127.0.0.1:8000/debug` 图形化完成。

<details>
<summary><b>展开查看进阶命令（官方字幕复检 / WSL2 vLLM 融合 / 归档补全 / 声纹 / 同步上云）</b></summary>

```powershell
# 检测过往无字幕 / ASR 分 P 是否已新出 B 站官方字幕（旧 ASR 覆盖，Qwen3 v2 自动融合）
python run.py check-official-subtitles --days 30              # 可选 --stats-only / --dry-run

# GPU 语音补录（推荐安装 requirements-asr-qwen3.txt + FFmpeg）
python run.py backfill-asr --engine auto --limit 0
# Windows 10x 提速：零 C 盘占用 WSL2 + vLLM 显存接力服务（12GB 显卡 ~190–208x 实时）
.\scripts\setup_wsl_vllm.ps1
.\scripts\start_wsl_vllm_server.ps1
.\scripts\fuse_official_qwen3.ps1                             # Qwen3 v2 + 官方字幕互补融合
.\scripts\retranscribe_qwen3.ps1                              # 重录存量 ASR 分 P

# 失效旧场次换源重定向 / 二创计画补漏与标签校准
python run.py replace-video BV1OLD000001 BV1NEW000002 --reason "官方原回放已隐藏"
python scripts/sync_archives.py --refresh-erchuang            # 可先加 --dry-run 预览

# 跨时期声纹发言人标注 & 新歌发现
python run.py build-voiceprint-bank
python run.py run-voiceprint --scope multi_and_watch --limit 0
python run.py update-lyrics --discover

# 一键增量更新并热同步上云 / 仅发布代码与公告
.\scripts\sync_to_cloud.ps1
.\scripts\deploy_code_only.ps1
```

</details>

<details>
<summary><b>展开查看仓库目录结构</b></summary>

```text
├── backend/                  # FastAPI 后端（公网 public_app / 本地运维 local_app）
│   ├── app.py                # 应用装配
│   ├── anti_scrape.py        # 会话签名、三窗口限流、防拖库预算与代理校验
│   ├── debug_console.html    # 本地一站式运维台（仅挂载于 /debug）
│   └── routers/              # public.py（公网接口）与 admin.py（本地运维 API）
├── frontend/                 # 纯静态公开前端（index.html / styles.css / app.js / config.js /
│                             #   session-overview.* / share-card.js / tour.* / annual-2026.html / month-1.html）
├── config/                   # 运行配置（全部支持热读取）
│   ├── up_list.json          # 6 位成员 UID、应援色、粉丝名与回放合集 ID
│   ├── correction_rules.json # 1,179 条分级纠错规则 + 493 组同音模糊词表
│   ├── lyrics/               # 38 首枝江原创曲官方歌词库
│   ├── announcements.json    # 站点公告与更新动态
│   └── feedback.json         # 反馈总开关与站长 B 站 UID
├── zhijiang_corpus/          # 核心引擎（db / ingest / archive_sync / normalizer / lyric_corrector /
│                             #   quality_audit / search / asr_backfill / subtitle_fusion / voiceprint /
│                             #   scene_tagger / sync_delta / metrics / feedback / cli）
├── scripts/                  # 部署、增量同步、WSL2 vLLM、归档补全与批处理脚本
├── tests/                    # 端到端流水线、词表不变量守卫、融合/ASR、反馈与反爬单测
├── DEPLOY.md / CHANGELOG.md  # 部署指南与详细更新记录
└── run.py                    # 统一 CLI 入口
```

</details>

<details>
<summary><b>展开查看公网 API 概览与反馈配置</b></summary>

云端通过 `uvicorn backend.app:public_app`（或 `python run.py serve --public-only`）仅暴露检索与受限反馈接口：

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | 健康检查 |
| `GET` | `/api/v1/config` | 实时读取反馈总开关与站长 UID（无缓存） |
| `GET` | `/api/v1/members` | 成员应援色、粉丝名与场景枚举元数据 |
| `GET` | `/api/v1/announcements` | 站点公告与更新动态（实时读取，无缓存） |
| `GET` | `/api/v1/stats` | 实时规模、时间跨度、最新回放与访问统计 |
| `GET` | `/api/v1/search` | 多维全文检索（支持模糊扩展、声纹筛选与换源重定向） |
| `GET` | `/api/v1/videos/{bvid}/subtitles` | 按时间窗口读取指定场次前后文（公网默认关闭 `/videos` 全量目录遍历） |
| `POST` | `/api/v1/feedback/subtitle` | 字幕准确度预设点击反馈（单 IP 限流 + 24h 幂等去重，无自由文本） |
| `POST` | `/api/v1/feedback/no-result` | 无结果疑似漏词/识别偏差反馈 |

`config/feedback.json` 中的 `enableFeedback` 可即时热切换反馈开关（无需重启，可通过 `ZJ_ENABLE_FEEDBACK` 覆盖）；若前端经 Cloudflare 等反代，请配置 `ZJ_FEEDBACK_TRUSTED_PROXY_CIDRS` 防伪造 `X-Forwarded-For`。完整云端部署见 [DEPLOY.md](DEPLOY.md)。

</details>

---

## 关于语料库文件（SQLite 数据库）获取说明

目前仓库**不直接挂全量 SQLite 数据库的公开下载链接**，主要考虑三点：
1. **避免脱离语境被断章取义**：在线站每条台词都绑定场次、时间轴和上下文，能减少被拿去带节奏的风险；
2. **明确开源边界**：[MIT License](LICENSE) 覆盖源码、Schema、纠错规则与脚本，字幕正文来源于直播语音识别结果，不便直接作为公开数据集挂出；
3. **数据仍在高频演进**：新回放持续融合入库、错词与声纹也在不断滚动校准，静态旧包很快会过时。

**按需使用建议**：
- **日常查台词 / 找切片**：直接用 [`zjdb.mprlzy.top`](https://zjdb.mprlzy.top)，免费且实时同步最新精修库；
- **数据分析 / 学术研究 / RAG / 个人小工具**：欢迎通过 B 站私信 [`@没品人类之一`](https://space.bilibili.com/396896138) 或提 Issue **简单聊聊用途**，正当非商业用途商量好后都可以分享（仅限约定用途、不二次公开分发）。

---

## 致谢与反馈

欢迎在 B 站私信 [`@没品人类之一`](https://space.bilibili.com/396896138) 或提交 [GitHub Issues](https://github.com/RicojrH/zhijiang-database/issues) 反馈错词、发言人误差、Bug 与功能建议！
