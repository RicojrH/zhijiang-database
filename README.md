# 枝江数据库 — 枝江直播回放 AI 字幕语料库与检索系统

面向二创剪辑师与社区粉丝的直播回放字幕语料库，覆盖 **嘉然、贝拉、乃琳、向晚、心宜、思诺** 等成员近 6 年直播回放（通过官方回放 + 第三方归档补齐 `2020-12` 至今持续更新，现已收录 **3,160+ 场 / 3,980+ 回放分 P、568 万+ 条精修字幕**——全库已完成 Qwen3-ASR v2 与 B 站官方 AI 字幕互补融合及 100% 声纹发言人标注，合并了官方字幕大量碎裂断句并消除绝大部分错词与 BGM 乱码）。系统集成了 B 站官方 AI 字幕增量抓取、过往无字幕/ASR 分 P 官方字幕复检覆盖、早期录播与二创计画缺失场次补全（智能优先无弹幕纯净版并剔除防撞车末尾分 P）、合集级场景标签校准、本地 GPU **Qwen3-ASR v2 + ForcedAligner**（支持 **WSL2 + vLLM 单进程双常驻 ~170–200x 极速推理**，兼容保留 `faster-whisper`）、**Qwen3 v2 与 B 站官方字幕互补融合**、跨时期双模型声纹发言人识别、专有名词纠错、同音/别称模糊检索、字幕点击纠错反馈、公网反爬防护与 SQLite WAL 零停服云端增量热同步。

- **作者**：B 站 [`@没品人类之一`](https://space.bilibili.com/396896138)
- **GitHub 仓库**：https://github.com/RicojrH/zhijiang-database
- **在线访问数据库**：https://zjdb.mprlzy.top
- **云端部署指南**：见 [DEPLOY.md](DEPLOY.md)
- **开源协议**：[MIT License](LICENSE)

> **关于语料库文件**：本仓库开源完整系统源码、建库 Schema、纠错词表与部署/同步脚本，**暂不直接提供 SQLite 数据库的公开下载链接**。如果你有二创工具、文本分析、学术研究或 RAG 等正当非商业需求，非常欢迎来找我聊聊用途，合适的话我可以把数据库分享给你～详见下方「[关于语料库文件（SQLite 数据库）获取方式的说明](#关于语料库文件sqlite-数据库获取方式的说明)」。

> **关于线上数据质量与复刻说明**：**线上数据库已全量完成 Qwen3-ASR v2 与 B 站官方 AI 字幕深度互补融合，与 B 站原始 AI 字幕存在显著代差**。线上网站（[`zjdb.mprlzy.top`](https://zjdb.mprlzy.top)）所使用的生产数据库，由站长将 **GPU 运行的 Qwen3-ASR v2 高精度语音识别数据** 与 **B 站官方 AI 字幕数据** 全库深度融合（合并碎裂断句、消除 13.6 万+ 条 BGM/外语乱码、保留真实中文演唱段与漏句补全，并完成专有名词纠错、早期录播补全与 100% 声纹发言人标注）构建而成——这也是本站相比直接搬运 B 站原始 AI 字幕的传统「字幕库」类网站的核心优势之一。如果复刻本项目时**仅抓取 B 站原始 AI 字幕**，会保留较多断句零碎、错别字、BGM 幻觉及无字幕缺口，**整体精度和完整度明显低于线上库**；如需接近线上效果，还需 GPU 执行 Qwen3-ASR 补录与融合流程。因此，日常查台词、找切片素材**强烈推荐优先直接使用在线检索站**。

---

## 核心特性

### 1. 公开检索前端与阅读体验（`frontend/`）
- **响应式纯静态前端**：零构建依赖，适配手机 / 平板 / 电脑（移动端采用紧凑顶栏、横向筛选条与底部抽屉交互，支持直达 B 站 App 精确空降），支持 **跟随系统 / 浅色 / 深色模式** 切换与成员卡片折叠/展开联动。
- **多维精准筛选**：按 6 位成员官方应援色区分角色，支持 **直播间多选、发言人多选（声纹识别，单播默认本人，可与直播间自由组合，自动过滤电影/动画/游戏原声）、场景多选（单播/双播/团播/特别场次）、日期范围、BV 号限定与同音/别称模糊扩展**。
- **面向剪辑的检索交互**：支持上下双翻页/跳页、前后 25 秒上下文展开、「**查本场**」一键浏览整场全部字幕、一键复制台词与精确秒级空降 B 站原视频；命中卡片清晰区分 **B 站官方 AI 字幕**、**Qwen3 + 官方互补融合字幕（专属融合徽章）** 与 **本地 ASR 补录**（按新旧引擎分层给出精准误差提示），并在检索提示栏醒目标注反爬与合规使用说明。
- **实时动态、Q&A 与轻量统计**：首页实时同步收录规模（含场次数与库体积）、时间跨度与最新收录回放直达，内置 **多色标签站点公告与更新动态看板**（实时读取 `config/announcements.json`）、常见问题 Q&A 及隐私友好访客/检索统计（`site_metrics.db` 独立隔离、单向截断哈希不存原始 IP）。
- **轻量字幕纠错**：搜索结果卡片仅提供「准确 / 不准确」和五种预设原因点击，不设备注输入框；提交成功后在浏览器本地记住状态。服务端以单 IP 每分钟 10 次限流、同 IP 对同字幕 24 小时幂等去重，跨增量同步时自动重映射 `subtitle_id` 并保留反馈快照，同时提供可热切换的总开关。

### 2. 前后端彻底分离、公网反爬与本地运维控制台（`backend/`）
- **公网受限 API（`public_app`）与反爬防护（`anti_scrape.py`）**：云端暴露只读检索接口和唯一受限反馈入口 `POST /api/v1/feedback/subtitle`，不提供 Cookie、备注正文或其它写操作；不挂载 `/debug` 且不对外公开检索热词。内置滑动窗口频率限制、恶意爬虫/空 UA/伪装 UA 拦截与单页参数保护。
- **本地运维台（`local_app` + `/debug`）**：仅本地开发模式启用（可选自动挂载同机「枝江记账本」联动应用并共享反馈开关），集成五大功能面板：
  - **字幕检索与已入库场次管理**：支持单条/按时间段批量修正发言人标签、场景标签批量修正与人工锁定、彻底删除指定分 P/场次，以及 **隐藏旧场次并换源重定向**（原回放失效后无缝映射至新 BV 补档，自动继承直播间/日期/场景元数据且检索不重复）；
  - **字幕纠错反馈审查**：支持切换查看本地/云端线上反馈列表、待核实筛选、高频报错热点聚合与一键总开关；点击「**查看本场**」直接定位至报错字幕并展开前后上下文，支持行内直接编辑正文与时间轴（自动按 BV/分P/时间/原文映射云端与本地字幕 ID）；
  - **抓取入库与归档管理**：B 站扫码登录、合集增量抓取、**指定 BV 号/链接预检与手动入库**、**过往无字幕/ASR 分 P 官方字幕复检覆盖/融合**（支持 Dry-Run 预览与安全停止）、**二创计画补漏/标签校准 & 飞书早期录播补全**；
  - **云端运维与数据统计**：一键云端增量热同步中心、**检索热词统计**（仅本地后台可见，支持拉取云端/本地真实去重热词与 Nginx 历史日志回填）、站点公告在线编辑发布（支持多色标签等级并自动破缓存）；
  - **GPU 语音识别与官方融合一体化工作台 & 声纹控制台**：统一管理无字幕补录、旧 ASR 升级重录与 `ai-zh` 场次 Qwen3 互补融合（含候选预览、融合进度统计与外部命令行任务自动纳管），配合声纹发言人标注控制台（支持进程树一键停止、每 5 秒同步实时进度与入库明细）。

### 3. 高性能中文全文检索
- 采用 **SQLite WAL + FTS5 外部内容索引 + 中英混排字符级分词**，568 万+ 条精修语料实测查询响应 **100~190 ms**，首页统计基于 `videos` 元数据表耗时 **< 5 ms**。
- 内置 [config/correction_rules.json](config/correction_rules.json) 分级专有名词纠错规则（支持历史时间界限条件规则与复合词保护）及同音/别称模糊扩展词表（如搜 `小海诺` 自动兼容 `小海螺/小螺`，搜 `心宜` 兼容未替换的 `心仪`），全局繁转简（`zhconv`）。
- 内置 [config/lyrics/zhijiang_original_songs.json](config/lyrics/zhijiang_original_songs.json) 枝江成员（嘉然、贝拉、乃琳、向晚、心宜、思诺、珈乐）37 首原创团曲/双人曲/个人单曲官方歌词库，通过**演唱簇验证 + 模糊拼音对齐**在入库时实时纠错，彻底防止歌词误识且绝不误伤日常口播。
- 内置轻量规则场景初筛（含 `【突击】` 单播优先策略与人工锁定防覆盖保护）。

### 4. 多源字幕采集、Qwen3-ASR v2 互补融合与 WSL2 vLLM 极速推理
- **官方 AI 字幕增量抓取**：精准直连 6 位成员 B 站「直播回放」合集/列表（`series_id`），断点续抓秒级跳过已入库场次；亦支持按任意指定 BV 号或 B 站链接预检并手动入库。
- **过往无字幕 / ASR 分 P 官方字幕复检（`check-official-subtitles`）**：针对过往因 B 站延迟生成而改用本地 ASR 补录或标记 `no_subtitle` / `asr_empty` 的分 P，按日期从新到旧复检 B 站字幕轨；一旦检测到官方字幕（`ai-zh` / CC），**若原分 P 为旧版 ASR（v1/Whisper）则自动覆盖，若为 Qwen3-ASR v2 则自动与官方字幕互补融合为 `fused-qwen3-ai-zh`**，同时保留人工锁定的场景标签、归档元数据与换源记录。日常一键同步会自动复检近 30 天内分 P 并对新场次自动执行融合。
- **第三方早期录播补全与二创计画对齐（`archive_sync.py`）**：
  - 补齐 `2020-12 ~ 2021-08-18` 官方未建回放前的早期录播，以及因超管警告/掐断等原因未生成官方回放的缺失场次；
  - **多 P 智能净化**：同 BV 下同时存在无弹幕/纯净版与弹幕版时优先取无弹幕版（无纯净版时再回退弹幕版），自动剔除防撞车末尾分 P（`防撞`/`❤`/超短占位）与重复弹幕独立 BV；
  - **合集级标签校准**：对照「二创计画」10 个官方分类合集自动修正并锁定存量错误 `scene_type`（同时保留 2025+ 生日会与多人联机突击特例）。
- **Qwen3-ASR v2 高精度识别与官方字幕互补融合（`asr_backfill.py` + `subtitle_fusion.py`）**：
  - **高精度 ASR v2**：优先使用 **Qwen3-ASR-1.7B / 0.6B + 温和 Silero VAD 长音频智能分段 + Qwen3-ForcedAligner-0.6B 强制字级时间戳对齐**，内置 `qwen-asr 0.0.6` 非 FA2 后端 8s 窗口注意力掩码热修补（Issue #213）、按主播与联动标题动态裁剪专有名词热词、口癖重复词防误杀与上下文复读拦截、标点优先/英文缩写保护断句（兼容保留 `faster-whisper` 与 `resplit-asr`），转完即删临时音频、零视频囤积；
  - **互补融合策略（`fused-qwen3-ai-zh`）**：以 Qwen3 v2 为口语主轨（带自然标点、专有名词更准、免疫纯英文/BGM 幻觉），自动过滤官方 `♪` 簇中的外语/BGM 乱码、保留并优先采用高中文占比的真实中文演唱段，对 Qwen3 偶发漏段从官方口语轨精准补漏；并按时间重叠自动继承原有声纹发言人标签（单播及无边界歧义场次直接免重跑声纹）。
- **WSL2 + vLLM 显存接力极速推理（10x 提速）**：
  - 针对 Windows 原生 Transformers Eager 推理在 12GB 显卡上利用率低（~15–22x）的问题，提供零 C 盘占用的 WSL2 vLLM 本地推理服务（[wsl_qwen3_vllm_server.py](scripts/wsl_qwen3_vllm_server.py)）；
  - 12GB 显卡（如 RTX 5070 Ti）自动启用 **`sleep_relay` 显存接力**（192 块宏批连续批处理跑 vLLM ASR → `sleep(1)` 毫秒释放 KV Cache → GPU 批跑 ForcedAligner → `wake_up()` 毫秒唤醒），实测完整 2h+ 直播端到端可达 **~190x–208x 实时**，且 Windows 侧主流程 0 MB 显存占用、原生保留 SQLite WAL 落库与全套 `.bat`/运维台无感自动接入。

### 5. 跨时期双模型声纹发言人识别引擎
- **双模型 448 维融合**：结合 **CAM++ (192d)** 与 **WeSpeaker CN-Celeb (256d)**，基于 2021~2026 早/中/近期分层单播特征训练判别分类头，克服跨年声线变化与 3D 动捕麦 / 2D 桌面麦域差异。
- **场景先验、自动初筛与融合继承**：ASR 完成后自动为 `unknown` 场次补齐场景初筛再进入声纹标注；按发布日期与场次类型动态收窄在籍候选成员（单播观影/反应回启用原声拒识线），结合 0.95s 句内滑窗与局部时间轴平滑，自动识别「单人」「A+B 合唱/换人」与「其他/原声」；融合场次支持按时间重叠继承已有声纹结果免重复计算。
- **低显存流式 GPU 批处理**：优先使用 `onnxruntime-gpu` + Kaldi Fbank（无 CUDA 时自动回退 CPU `sherpa-onnx`），通过流式 WAV 切片、帧预算分桶批处理与多线程预取消除内存/显存 OOM，支持断点续跑。

### 6. SQLite WAL 零停服增量热同步上云
- 本地与云端通过 `sync-manifest` 比对分 P 签名（含 `subtitle_lan`、`subtitle_status`、`line_count`、`voiceprint_status`、`updated_at` 与本地删除检测），仅打包传输新增或变动分 P（通常几百 KB ~ 几 MB），云端 `apply-delta` 在 WAL 模式下热写入并自动增量更新 FTS5，**零停服、零全量覆盖**。
- 额外支持 **纯场景标签热补丁（`apply-scene-tags`）**、**纯声纹发言人热补丁（`apply-speakers`，零 FTS5 重写）**、**仅发布代码与公告（`deploy_code_only.ps1`）** 以及 **Nginx 访问日志幂等回填历史 UV/PV 与热搜（`backfill-metrics`）**。

---

## 目录结构

```text
├── backend/                          # FastAPI 独立后端（公网受限 API public_app / 本地运维 local_app）
│   ├── app.py
│   ├── anti_scrape.py                # 公网滑动窗口限流、恶意爬虫/UA 过滤与参数安全守卫
│   ├── debug_console.html            # 本地一站式运维控制台（仅本地模式挂载在 /debug）
│   └── routers/
│       ├── public.py                 # 公网检索 API + 受限字幕点击反馈
│       └── admin.py                  # 本地私有运维 API (/api/v1/admin/*)
├── frontend/                         # 纯静态公开前端（可直接托管至 Cloudflare Pages / Nginx / FastAPI）
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── config.js                     # 唯一前端配置入口（API_BASE / 作者 / GitHub 链接）
├── config/
│   ├── up_list.json                  # 6 位成员 UID、应援色、粉丝名与「直播回放」合集 ID
│   ├── correction_rules.json         # 分级专有名词纠错规则（含时间条件）与同音模糊词表
│   ├── lyrics/zhijiang_original_songs.json # 枝江 37 首原创团曲/双人曲/单曲官方歌词库
│   ├── announcements.json            # 站点公告与更新动态（实时生效，无需重启服务）
│   └── feedback.json                 # 两站共用反馈开关与 B 站 UID（实时生效）
├── zhijiang_corpus/                  # 核心引擎层
│   ├── db.py / schema.sql            # SQLite WAL + FTS5 建库、换源重定向与表结构定义
│   ├── bilibili_client.py / wbi.py   # B 站 WBI 签名与回放/字幕客户端
│   ├── ingest.py                     # 合集/指定 BV 增量抓取、官方字幕复检覆盖 ASR 与本地导入
│   ├── archive_sync.py               # 飞书早期录播与二创计画 10 合集去重补录、多 P 净化与标签校准
│   ├── cleaner.py / normalizer.py    # 字幕清洗、繁转简与专有名词纠错
│   ├── lyrics_library.py / lyric_corrector.py # 枝江原创曲官方歌词库管理与演唱簇拼音对齐纠错引擎
│   ├── tokenizer.py / search.py      # 中英混排字符级分词、全文/声纹复合检索与 ASR 来源分类
│   ├── asr_backfill.py               # 多引擎本地 GPU ASR（Qwen3-ASR v2 / WSL2 vLLM / ForcedAligner / Whisper）
│   ├── subtitle_fusion.py            # Qwen3-ASR v2 + B 站官方字幕互补融合、演唱保留、BGM 乱码过滤与声纹继承
│   ├── voiceprint.py                 # CAM++ + WeSpeaker 跨时期声纹发言人识别引擎
│   ├── scene_tagger.py               # 直播场景轻量规则初筛（单播/双播/团播/特别场）
│   ├── sync_delta.py / cloud_ops.py  # SQLite WAL 增量热同步与云端运维编排
│   ├── metrics.py                    # 隐私友好 UV/PV/检索统计、检索热词统计与 Nginx 日志回填
│   ├── feedback.py                   # 字幕点击反馈存取、去重、限流与可信代理 IP 解析
│   └── cli.py                        # 统一命令行入口
├── scripts/
│   ├── deploy_cloud.sh               # Ubuntu 云端公网 API 服务一键部署脚本
│   ├── sync_to_cloud.ps1             # Windows 本地增量抓取 + 官方字幕复检 + 增量热同步上云脚本
│   ├── deploy_code_only.ps1          # 仅发布线上代码与公告（可选附带增量补丁）
│   ├── run_asr_backfill.ps1          # Windows GPU 多进程分片 ASR 补录脚本
│   ├── retranscribe_qwen3.ps1        # 使用 Qwen3-ASR 重录存量 ASR 分 P 脚本
│   ├── fuse_official_qwen3.ps1       # Qwen3-ASR v2 + B 站官方字幕互补融合脚本
│   ├── setup_wsl_vllm.ps1            # WSL2 + vLLM 零 C 盘占用一键部署脚本（配 wsl_install_env.sh）
│   ├── start_wsl_vllm_server.ps1     # 一键拉起 WSL2 vLLM 推理服务（配 wsl_qwen3_vllm_server.py，12GB 卡自动显存接力 ~200x）
│   ├── retranscribe_legacy_asr.ps1   # 旧版粗断句 ASR 重录脚本（兼容保留）
│   ├── sync_archives.py              # 飞书早期录播补全 + 二创计画补漏与标签校准 CLI
│   └── run_vp_then_asr.py            # 声纹标注 → GPU ASR → 纠错/初筛全自动串联编排脚本
├── tests/
│   ├── test_pipeline.py              # 端到端单元测试（入库、检索、ASR/官方覆盖、换源、增量同步）
│   ├── test_subtitle_fusion_and_asr.py # Qwen3 互补融合、声纹继承、运维融合台与 vLLM HTTP 协议测试
│   ├── test_feedback.py              # 字幕点击反馈、限流、去重、开关与跨同步 ID 重映射测试
│   ├── test_archive_sync.py          # 多 P 净化筛选与归档对齐单元测试
│   └── test_anti_scrape.py           # 公网反爬限流与 UA 过滤单元测试
├── CHANGELOG.md                      # 版本更新记录
├── DEPLOY.md                         # GitHub 开源与云端公网部署完整教程
├── requirements.txt                  # 核心与云端后端轻量依赖
├── requirements-asr-qwen3.txt        # 本地 GPU Qwen3-ASR + ForcedAligner 补录可选依赖（推荐）
├── requirements-asr.txt              # 本地 GPU Whisper 补录可选依赖（兼容保留）
└── run.py                            # CLI 启动入口
```

---

## 快速开始（本地开发与自建库）

> **复刻前提示**：仅执行第 1 节「基础环境与数据抓取」只会拉取 B 站原始 AI 字幕，与线上站长维护的 Qwen3-ASR + 官方字幕融合库差异较大、识别精度较低。如果只是日常查台词或找二创素材，**建议优先直接使用在线检索站 [`zjdb.mprlzy.top`](https://zjdb.mprlzy.top)**；若自建库需要接近线上精度，请在基础抓取后继续运行第 2 节的本地 GPU **Qwen3-ASR 补录 / 官方字幕互补融合** 流程。

### 1. 基础环境与数据抓取

```powershell
# 1. 创建虚拟环境并安装核心依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 初始化数据库 & 扫码登录 B 站（抓取 ai-zh 官方 AI 字幕需要登录态）
python run.py init-db
python run.py login

# 3. 抓取直播回放 AI 字幕（默认直连 6 人各自的「直播回放」列表，--limit 0 为全量）
python run.py ingest-up all --limit 5
# 或按指定 BV 号 / B 站链接抓取（支持 --preview 预检）
python run.py ingest-bvid BV1xx411c7mD --preview
python run.py ingest-bvid BV1xx411c7mD

# 4. 专有名词纠错 + 原创曲歌词对齐纠错 + 场景初筛 + FTS5 索引优化
python run.py normalize-corpus
python run.py correct-lyrics --all-parts --workers 8
python run.py update-lyrics --discover        # 发现 QQ 音乐成员新发布但未收录的原创新歌
python run.py tag-scenes --only-unknown
python run.py optimize-db

# 5. 启动本地服务
#    公开前端:   http://127.0.0.1:8000/
#    本地运维台: http://127.0.0.1:8000/debug
#    API 文档:   http://127.0.0.1:8000/docs
python run.py serve
```

### 2. 进阶功能（官方字幕覆盖 ASR / GPU ASR 补录 / 声纹标注 / 增量上云）

```powershell
# [推荐] 检测过往无字幕 / 本地 ASR 分 P 是否已新生成 B 站官方字幕，有则覆盖旧 ASR
python run.py check-official-subtitles --stats-only           # 仅查看候选统计
python run.py check-official-subtitles --dry-run              # 仅预览不写库
python run.py check-official-subtitles --days 30              # 覆盖近 30 天新出官方字幕的分 P（不传 --days 为全量）

# [可选] GPU 语音补录（推荐安装 requirements-asr-qwen3.txt 与 FFmpeg；--engine auto 自动优先 Qwen3-ASR）
python run.py backfill-asr --engine auto --limit 0
# [推荐·10x 提速] Windows 下可用 WSL2 + vLLM 显存接力服务（12GB 显卡实测 ~190x–208x 实时）
.\scripts\setup_wsl_vllm.ps1                  # 首次部署 Ubuntu-ASR + vLLM 到 E 盘（零 C 盘占用）
.\scripts\start_wsl_vllm_server.ps1           # 启动服务后，下方融合/重录脚本与运维台会自动走 vLLM 通道
# Qwen3-ASR v2 与官方字幕互补融合 / 重录存量 ASR 分 P（均支持断点续跑）
.\scripts\fuse_official_qwen3.ps1
.\scripts\retranscribe_qwen3.ps1

# [可选] 隐藏已失效旧场次并换源重定向至已入库新 BV
python run.py replace-video BV1OLD000001 BV1NEW000002 --reason "官方原回放已隐藏"

# [可选] 二创计画 10 合集补漏 + 标签校准 & 早期录播补全（支持 --dry-run 预览）
python scripts/sync_archives.py --refresh-erchuang --dry-run
python scripts/sync_archives.py --refresh-erchuang

# [可选] 跨时期声纹发言人标注（优先 CUDA GPU 批量推理，支持断点续跑）
python run.py build-voiceprint-bank
python run.py run-voiceprint --scope multi_and_watch --limit 0

# [可选] Windows 一键增量更新（抓新 → 近 30 天官方字幕复检覆盖 → ASR 补录 → 纠错/初筛 → 零停服同步上云）
.\scripts\sync_to_cloud.ps1
# 仅同步线上代码与公告（不传数据库）
.\scripts\deploy_code_only.ps1
```

> 本地所有运维功能（扫码登录、合集/指定 BV 抓取、官方字幕复检覆盖 ASR、场次换源与删除、场景与发言人修正、检索热词统计、公告编辑、GPU ASR、声纹标注与一键上云）均可在 `http://127.0.0.1:8000/debug` 中图形化一键操作。

---

## 公网 API 概览

云端部署通过 `uvicorn backend.app:public_app`（或 `python run.py serve --public-only`）暴露以下检索接口和唯一受限反馈入口：

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | 服务健康检查 |
| `GET` | `/api/v1/config` | 实时读取反馈总开关与 B 站 UID（无缓存） |
| `GET` | `/api/v1/members` | 6 位成员应援色、粉丝名与场景类型元数据 |
| `GET` | `/api/v1/announcements` | 站点公告与更新动态（实时读取，无缓存） |
| `GET` | `/api/v1/stats` | 语料库实时规模（含场次数与库体积）、最新回放、成员分布与访客/检索统计 |
| `GET` | `/api/v1/search` | 全文检索（支持 `up_name` 直播间、`speaker` 声纹发言人、场景、日期、BV、模糊扩展、换源自动重定向与上下文） |
| `GET` | `/api/v1/videos` | 分页浏览已收录的直播回放分 P 列表 |
| `GET` | `/api/v1/videos/{bvid}/subtitles` | 按时间窗口读取指定场次的前后上下文字幕（支持换源自动重定向） |
| `POST` | `/api/v1/feedback/subtitle` | 仅提交字幕 ID、搜索词、准确判定与预设原因；带白名单校验、限流与 24 小时去重 |

### 反馈总开关与管理

`config/feedback.json` 中的 `enableFeedback` 可即时控制字幕反馈按钮、公网提交接口与记账本纠错/漏记入口；修改后无需重启。`bilibiliUid` 为记账本引导使用的站长 B 站 UID（当前项目默认 `396896138`）。

- 本地运维台反馈页右上角提供“一键关闭反馈 / 一键开启反馈”按钮：本地来源直接原子更新配置 JSON，云端来源通过 SSH 更新线上配置，保存后即时生效。
- 两站同机部署时，可让 `ZJ_FEEDBACK_CONFIG_PATH` 与 `LEDGER_FEEDBACK_CONFIG_PATH` 指向同一份文件，实现真正的一键全站关闭。
- 环境变量 `ZJ_ENABLE_FEEDBACK`、`ZJ_BILIBILI_UID`（记账本对应 `LEDGER_*`）可覆盖文件值。
- 本地运维台「字幕纠错反馈」默认查看本地库，也可通过现有 SSH 配置选择云端线上库，直接处理生产反馈。管理路由只在 `local_app` 挂载。
- 同机 Caddy/Nginx 回环代理默认受信任；Cloudflare 等上游请把出口网段写入 `ZJ_FEEDBACK_TRUSTED_PROXY_CIDRS`，避免客户端伪造 `X-Forwarded-For`。

完整部署流程（Ubuntu 一键脚本 `scripts/deploy_cloud.sh`、Caddy/Nginx 反代限流与 Cloudflare Pages 托管）请参考 [DEPLOY.md](DEPLOY.md)。

---

## 关于语料库文件（SQLite 数据库）获取方式的说明

有不少朋友通过 GitHub Issue 或 B 站私信来问，能不能把整理好的 568 万+ 条精修 SQLite 语料库直接打包放到网上公开下载。目前**仓库里暂不直接挂全量数据库文件的公开下载链接**，主要是有下面几层小顾虑：

1. **避免被拿去断章取义或乱用**
   公开检索站的初衷是方便大家二创剪辑和找回放，所以站内会把每条字幕都对应到具体场次、时间轴和上下文。如果直接把全量库丢到公网随便下，担心被拿去做脱离语境的带节奏或者奇怪的用途。
2. **明确开源边界**
   仓库里的 [MIT License](LICENSE) 覆盖的是代码、数据库 Schema、清洗/纠错规则和部署脚本。字幕本身来源于主播的直播内容与语音识别结果，直接作为公开数据集挂出来不太合适。
3. **数据还在持续更新和纠错**
   语料库一直在滚动增量更新，新回放会自动跑 Qwen3-ASR v2 融合与声纹标注，平时也在根据大家反馈修错词和补档换源。静态公开的旧包很快就会过时，也没法同步后续的修正。

**如果你需要使用数据，欢迎这样来找我：**
- **日常查台词、找切片素材**：直接用在线检索站 [`zjdb.mprlzy.top`](https://zjdb.mprlzy.top) 就好，免费且实时同步最新的融合字幕与声纹标注，省心又准确；
- **学习实现或想自己搭一套**：仓库已经完整开源了从抓取、清洗、GPU 语音补录/融合、声纹识别到前后端检索的全部代码，按上方「快速开始」就能跑起来（只抓 B 站原始 AI 字幕的话精度会低一些，想接近线上效果需要再配合 GPU 跑 Qwen3-ASR 补录和融合）；
- **需要数据库做分析 / 研究 / RAG / 个人小工具**：别客气，直接通过 B 站私信 [`@没品人类之一`](https://space.bilibili.com/396896138)（或者提 Issue）跟我打个招呼、**简单说说你的用途**就行。只要是正当的非商业用途，商量好了我都会把数据库（或你需要的那部分数据）发给你的～麻烦只用于约定用途，不要再二次公开分发就 OK。

感谢大家对项目的喜欢和支持，有问题随时找我聊！

---

## 致谢与反馈

欢迎通过 B 站 [`@没品人类之一`](https://space.bilibili.com/396896138) 或 [GitHub Issues](https://github.com/RicojrH/zhijiang-database/issues) 反馈错词、场景标签误差、Bug 与功能建议！
