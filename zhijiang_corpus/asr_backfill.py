"""无自带字幕补录 + 已推理场次重录 + 多引擎本地 GPU ASR 流水线模块（支持 Qwen3-ASR / faster-whisper）.

核心架构（Producer-Consumer 流水线 + 可插拔本地 GPU ASR 引擎）：
  1. 预取线程池（--prefetch N）：后台并发拉取纯音频 DASH 流 + FFmpeg 转 16kHz 单声道 WAV，放入有界队列；
  2. 可插拔本地 GPU 推理引擎（--engine qwen3|whisper|auto）：
     - qwen3（推荐）：Qwen3-ASR-1.7B / 0.6B + Silero/能量长音频智能分段 + Qwen3-ForcedAligner-0.6B 精准时间戳融合，
       支持枝江专有名词 Context 注入，中文口语/中英混说/带 BGM 直播精度显著优于 Whisper；
     - whisper（兼容保留）：faster-whisper + BatchedInferencePipeline 词级时间戳推理；
  3. 灵活重推理筛选（--retranscribe none|legacy|whisper|asr_all|all + --source-lan/--date-from/--date-to/--bvid）：
     - 支持对已用旧 ASR（或指定场次）推理过的分 P 一键升级重录，自动跳过已用当前目标模型完成的分 P（断点续跑），
       并在覆盖写入新字幕时自动重置 voiceprint_status 以便后续重跑声纹标注；
  4. 同一套 cleaner（自动繁转简 + 枝江词表纠错）+ tokenizer + SQLite WAL 写入管道，每完成 1 个分 P 立刻落库并删临时音频。
"""

from __future__ import annotations

import contextlib
import difflib
import gc
import importlib.util
import inspect
import json
import logging
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .bilibili_client import BilibiliClient
from .cleaner import (
    CleanedSubtitleItem,
    clean_bcc_payload,
    clean_subtitle_text,
    is_noise_line,
    normalize_timestamp,
)
from .config import AppConfig, PROJECT_ROOT
from .db import CorpusDB, SubtitleRow, VideoRecord, _parse_extra_meta, is_manual_subtitle_source
from .scene_tagger import classify_video_scene

ProgressCallback = Callable[[str], None]

SUPPORTED_ASR_ENGINES = ("auto", "qwen3", "whisper")
SUPPORTED_QWEN3_BACKENDS = ("auto", "transformers", "vllm", "vllm-http")
VALID_RETRANSCRIBE_MODES = ("none", "legacy", "whisper", "asr_all", "official_fuse", "all")

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_QWEN3_MODEL = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_QWEN3_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_QWEN3_VLLM_URL = "http://127.0.0.1:18923"

QWEN3_MODEL_ALIASES: Dict[str, str] = {
    "1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
}

_QWEN3_LANGUAGE_MAP: Dict[str, Optional[str]] = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "auto": None,
    "": None,
}

DEFAULT_ZHIJIANG_PROMPT = (
    "以下是B站虚拟偶像嘉然、贝拉、乃琳、向晚、心宜、思诺"
    "（A-SOUL、枝江娱乐、闪耀舞台、嘉心糖、顶碗人、贝极星、奶淇琳、心球仪、小海诺、小心思、小作文）的中文直播回放字幕。"
)

DEFAULT_ZHIJIANG_QWEN3_CONTEXT = (
    "A-SOUL、aulos、姐仨、枝江、枝江娱乐、闪耀舞台、枝江大学、枝江大学习、枝江学院、枝江大楼、枝江合宿夜、枝江永远的困、枝江话事人、一个魂、魂魂、小心思、驼驼、驼姐、驼子、姐姐驼、企鹅驼、领导驼、经纪驼、舞美驼、羊小驼、老天驼、睁眼驼、A驼、阿草、羊驼、"
    "巨龙、延毕、延毕生、代肝、ABCC、播播间、小连杀、月薪喵、HE姐、BE姐、嘉贝、嘉贝私教课、音游、狐狸塑、猫塑、"
    "嘉然、嘉然今天吃什么、嘉然 Diana、Diana、蒂娜、Dina、顿顿解馋、圣嘉然、然然、然宝、然比、然姐、然总、王嘉然、毕嘉然、然部长、然不长、然臀、艾池繁、嘉然艾池繁、嘉心糖、糖糖、小草莓、玉米粑粑、梗天使、矮矮全责、糕糕、雪糕、小白毛、"
    "贝拉、贝拉kira、Bella、拉姐、拉拉、贝极星、星宝、BK0717、BK0717星云、冰山美人、山药姐、山药妹、聪明二宝、枝江唯一的姐、拉片有约、"
    "乃琳、乃琳Queen、乃琳困、Eileen、小琳、乃老师、乃老师放映室、乃宝、乃比、乃姐、琳宝、琳总、琳姐、琳琳、困困、乃依、乃依工作室、乃王木木、奶淇琳、困老师、东嘎西嘎哈米嘎、多贼啦、"
    "向晚、向晚大魔王、Ava、小晚、晚晚、晚宝、晚比、晚姐、晚总、晚指导、王向晚、晚言晚语、顶碗人、水母、"
    "心宜、心宜不是心仪、心宜 Fiona、Fiona、欧欧娜、心旷神宜、小宜、宜宝、宜宜、宜总、宜姐、心球仪、球宝、小海豹、今日宜心动、沦陷讯号、宜宝放映室、小宜放映室、"
    "思诺、思诺snow、Gladys、诺宝、小诺、诺诺、诺姐、小海诺、小海螺、小螺、让风传递、让海听见、大狮子、大西几、八老师、爱七日、铁柱、"
    "乃贝、喜拉乃、嘉晚饭、糖瓷碗、果丹皮、憨次方、小作文、锐评、二创、切片man、同接、歌回、单播、双播、B限、企业势、弹幕姬、难绷、嗑CP、颜文字、homie、official、突脸、工位、类魂、立绘、桃源恋歌、寄明月、达拉崩吧、猫中毒、黑魔法学院、传说的世界、恋爱过敏源、蓓蕾、蓓蕾Bud、风与花、绽放Bloom、心跳同频、困就不起来、超时空辉夜姬、辉夜姬、"
    "鸣潮、老库、星声、漂泊者、无冠者、守岸人、岸宝、爱弥斯、千咲、琳奈、莫宁、锁暝、心月狐、谛天鉴、哀莫西什、弦理回环、解弦之眼、卡提希娅、珂莱塔、坎特蕾拉、嘉贝莉娜、露帕、弗洛洛、岁主、拉古那、黎那汐塔、星炬学院、声骸、夏空、变奏、钩锁、小莫比、碎铠、吟霖、今州杯、寰宇琼英、战双帕弥什、碑火铸脊、拉弥亚、七实、卡俄斯、罗塞塔、糕手杯、闪耀吧噜咪、噜咪、光灵、星彩、星愿节、普巴、拍立得、亲签、有点宜思、TDA、泛式"
)

BASE_ZHIJIANG_QWEN3_CONTEXT = (
    "A-SOUL、aulos、姐仨、枝江、枝江娱乐、闪耀舞台、枝江大学、枝江大学习、枝江学院、枝江合宿夜、一个魂、魂魂、小心思、驼驼、驼姐、姐姐驼、经纪驼、舞美驼、羊小驼、阿草、"
    "巨龙、延毕、延毕生、代肝、ABCC、播播间、小连杀、月薪喵、"
    "嘉然、Diana、蒂娜、然然、然宝、然比、然姐、然总、贝拉、拉姐、山药姐、山药妹、二宝、乃琳、小琳、琳总、琳姐、乃老师、乃宝、乃琳困、"
    "向晚、小晚、晚晚、晚比、心宜、Fiona、小宜、宜宝、宜总、思诺、Gladys、诺宝、小诺、"
    "乃贝、喜拉乃、嘉晚饭、糖瓷碗、果丹皮、憨次方、小作文、锐评、同接、歌回、单播、双播、B限、二创、homie、official、突脸、工位、类魂、立绘、猫中毒、黑魔法学院、传说的世界、恋爱过敏源"
)

_LEGACY_JIALE_CUTOFF_DATE = "2022-05-10"

# 仅在标题命中对应作品/游戏关键词时才按需注入，避免在无关回放中产生 Prompt Bleed 幻觉（如 Ave Mujica）
TITLE_TRIGGERED_QWEN3_CONTEXT: Tuple[Tuple[re.Pattern[str], Tuple[str, ...]], ...] = (
    (re.compile(r"母鸡卡|mujica|mygo|邦邦|bang", re.IGNORECASE), ("母鸡卡", "Ave Mujica", "MyGO", "丰川祥子", "若叶睦")),
    (re.compile(r"魔裁|魔女审判", re.IGNORECASE), ("魔裁", "魔法少女的魔女审判")),
    (re.compile(r"绣湖|rusty\s*lake", re.IGNORECASE), ("绣湖",)),
    (re.compile(r"本所|不可思议", re.IGNORECASE), ("本所七大不可思议",)),
    (re.compile(r"博德之门", re.IGNORECASE), ("博德之门",)),
    (re.compile(r"人狼村", re.IGNORECASE), ("人狼村",)),
    (
        re.compile(r"鸣潮|wuthering", re.IGNORECASE),
        (
            "鸣潮", "老库", "漂泊者", "无冠者", "无妄者", "守岸人", "岸宝", "珂莱塔", "卡提希娅", "莫宁",
            "爱弥斯", "千咲", "千咲妹", "琳奈", "锁暝", "州监", "谛天鉴", "心月狐", "玄方城", "哀莫西什",
            "弦理回环", "解弦之眼", "坎特蕾拉", "嘉贝莉娜", "露帕", "弗洛洛", "洛可可", "莫特斐", "相里要",
            "维里奈", "罗蕾莱", "赫卡忒", "英白拉多", "利维亚坦", "翡萨烈", "残星会", "岁主", "残象", "鸣式",
            "声骸", "星声", "黑海岸", "乘霄山", "黎那汐塔", "七丘", "星炬学院", "穗波市", "拉海洛", "云闪之鳞",
            "西格莉卡", "陆赫斯", "达妮娅", "共鸣者", "芙露德莉斯", "深空联合", "溯流仪", "定玄卫", "秘日六席", "换日仪式",
            "新联邦", "灰岭能源", "露西尔", "拉比卢", "淘金客", "水牛岩", "普罗米厄", "沙多里斯", "变奏", "钩锁", "小莫比", "碎铠", "吟霖", "今州杯", "寰宇琼英",
        ),
    ),
    (re.compile(r"三角洲|摸金|打洲", re.IGNORECASE), ("三角洲", "打洲", "摸金", "撤离", "撤离点", "哈夫克", "塞伊德", "长弓溪谷", "零号大坝", "机密大坝", "巴克什", "普巴", "航天基地", "非洲之心", "跑刀", "糕糕", "雪糕", "小白毛")),
    (re.compile(r"战双|帕弥什", re.IGNORECASE), ("战双帕弥什", "帕弥什", "露西亚", "拉弥亚", "升格者", "比安卡", "七实", "卡俄斯", "罗塞塔", "糕手杯", "灰鸦", "薇拉", "邦比娜塔", "卡列尼娜", "异聚塔", "逆元装置", "意识海", "异核生物", "保育区", "艾斯琳", "莫莉诺厄")),
    (re.compile(r"噜咪|闪耀吧", re.IGNORECASE), ("闪耀吧噜咪", "噜咪", "光灵", "星彩", "星愿节")),
    (re.compile(r"辉夜", re.IGNORECASE), ("超时空辉夜姬", "辉夜姬")),
    (re.compile(r"终末地|明日方舟", re.IGNORECASE), ("终末地", "佩丽卡", "陈千语", "庄方怡")),
    (re.compile(r"空洞|丝之歌|silksong", re.IGNORECASE), ("空洞骑士", "丝之歌")),
    (re.compile(r"只狼|sekiro", re.IGNORECASE), ("只狼", "弦一郎", "仙峰寺")),
    (re.compile(r"纸嫁衣", re.IGNORECASE), ("纸嫁衣", "聂莫黎", "聂莫琪")),
    (re.compile(r"命运扳机", re.IGNORECASE), ("命运扳机",)),
    (re.compile(r"haishin|深夜诡异直播", re.IGNORECASE), ("Haishin", "拓野", "堀川", "homie", "突脸")),
)

_TITLE_QUOTED_TERM_RE = re.compile(r"[《「『\"“]([^》」』\"”]{2,14})[》」』\"”]")
_TITLE_EN_TERM_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9\-]{2,18})\b")
_TITLE_EN_STOPWORDS = frozenset({
    "live", "vod", "bgm", "new", "the", "and", "for", "with", "from", "part", "day", "night",
    "game", "play", "show", "time", "happy", "birthday", "special", "studio", "official",
})


def _extract_dynamic_title_terms(title: str) -> List[str]:
    """从单场回放标题中动态抽取书名号专名与英文游戏/作品名（如 Haishin、RERE），减少新游首播漏识."""
    if not title:
        return []
    found: List[str] = []
    seen: set[str] = set()
    for m in _TITLE_QUOTED_TERM_RE.finditer(title):
        tok = m.group(1).strip()
        if tok and tok.lower() not in seen:
            seen.add(tok.lower())
            found.append(tok)
    for m in _TITLE_EN_TERM_RE.finditer(title):
        tok = m.group(1).strip()
        low = tok.lower()
        if low in _TITLE_EN_STOPWORDS or low in seen:
            continue
        # 过滤纯日期/常见标号如 2026/P1/3D/2D
        if re.fullmatch(r"(?:p\d+|\d+d|bv[0-9a-z]+)", low):
            continue
        seen.add(low)
        found.append(tok)
    return found[:6]

MEMBER_QWEN3_CONTEXT: Dict[str, Tuple[str, ...]] = {
    "嘉然": (
        "嘉然", "嘉然今天吃什么", "嘉然 Diana", "Diana", "蒂娜", "Dina", "戴安娜", "顿顿解馋", "圣嘉然", "王嘉然", "毕嘉然", "艾池繁", "嘉然艾池繁",
        "然然", "然宝", "然比", "然姐", "然总", "然部长", "然不长", "然臀", "小嘉然", "播播间", "HE姐", "BE姐", "嘉贝", "嘉贝私教课", "蓓蕾", "蓓蕾Bud",
        "嘉心糖", "糖糖", "小草莓", "玉米粑粑", "猫中毒", "梗天使", "嘉晚饭", "糖瓷碗",
        "矮矮全责", "糕糕", "雪糕", "小白毛", "TDA",
        "鸣潮", "老库", "星声", "漂泊者", "无冠者", "守岸人", "岸宝", "珂莱塔", "爱弥斯", "千咲", "琳奈", "莫宁", "锁暝", "哀莫西什", "碎铠", "吟霖", "今州杯",
    ),
    "贝拉": (
        "贝拉", "贝拉kira", "Bella", "拉姐", "拉拉", "小贝拉", "贝极星", "星宝", "BK0717", "BK0717星云",
        "冰山美人", "山药姐", "山药妹", "聪明二宝", "二宝老师", "枝江唯一的姐", "枝江学院", "拉片有约", "乃贝", "喜拉乃", "憨次方", "嘉贝", "嘉贝私教课", "蓓蕾", "蓓蕾Bud",
        "战双帕弥什", "碑火铸脊", "拉弥亚", "七实", "卡俄斯", "罗塞塔", "糕手杯", "灰鸦", "薇拉", "终末地", "佩丽卡",
    ),
    "乃琳": (
        "乃琳", "乃琳Queen", "乃琳困", "Eileen", "小琳", "小琳得志", "困老师", "困困", "乃依", "乃依工作室",
        "乃老师", "乃老师放映室", "乃宝", "乃比", "乃姐", "琳宝", "琳总", "琳姐", "琳琳", "乃王木木", "奶淇琳",
        "东嘎西嘎哈米嘎", "多贼啦", "枝江永远的困", "风与花", "困就不起来", "狐狸塑", "乃贝", "喜拉乃", "果丹皮", "同接", "企业势", "个人势",
        "鸣潮", "老库", "星声", "漂泊者", "无冠者", "守岸人", "岸宝", "爱弥斯", "千咲", "琳奈", "莫宁", "锁暝", "心月狐", "谛天鉴", "卡提希娅", "珂莱塔", "碎铠", "吟霖", "今州杯",
    ),
    "向晚": (
        "向晚", "向晚大魔王", "Ava", "小晚", "晚晚", "晚宝", "晚比", "晚总", "晚指导",
        "王向晚", "晚言晚语", "小向晚", "顶碗人", "水母", "风与花", "嘉晚饭", "糖瓷碗", "果丹皮", "憨次方",
    ),
    "心宜": (
        "心宜", "心宜不是心仪", "心宜 Fiona", "Fiona", "欧欧娜", "心旷神宜", "小宜", "宜宝", "宜宜", "宜总", "宜姐",
        "心球仪", "球球", "球宝", "小心思", "小海豹", "今日宜心动", "沦陷讯号", "宜宝放映室", "小宜放映室", "枝江小太阳", "闪耀舞台", "驼姐", "驼驼", "姐姐驼", "企鹅驼", "经纪驼", "舞美驼", "羊小驼", "哈夫克", "闪耀吧噜咪", "噜咪", "光灵", "星彩", "星愿节", "有点宜思", "拍立得", "亲签",
    ),
    "思诺": (
        "思诺", "思诺snow", "Gladys", "诺宝", "小诺", "诺诺", "诺姐",
        "小海诺", "小海螺", "小螺", "小心思", "让风传递", "让海听见", "大狮子", "大西几", "八老师", "爱七日", "铁柱",
        "枝江邓紫棋", "枝江醋鱼", "枝江醋驼", "闪耀舞台", "驼姐", "驼驼", "姐姐驼", "经纪驼", "舞美驼", "羊小驼", "闪耀吧噜咪", "噜咪", "光灵", "星彩", "星愿节", "有点宜思", "拍立得", "亲签",
        "鸣潮", "老库", "星声", "漂泊者", "无冠者", "守岸人", "岸宝", "爱弥斯", "千咲", "琳奈", "锁暝", "黄枫谷", "厉飞雨", "墨大夫", "南宫婉",
    ),
}

_GROUP_CONTEXT_TITLE_RE = re.compile(
    r"团播|周年|生日会|嘉年华|演唱会|全员|大联欢|茶话会|游戏夜|夜谈会|四周年|五周年|六周年",
    re.IGNORECASE,
)

_MULTILINGUAL_TITLE_RE = re.compile(
    r"3D|歌回|歌舞|唱跳|歌会|歌友会|K歌|歌曲|歌手|弹唱|唱歌|听歌|点歌|KTV|英文|英语|外语|日语|日文|韩语|韩文|粤语|港乐|翻唱|唱见|演唱会|音乐会|音乐节|声乐|周年|生日会|生日回|纪念直播|纪念回",
    re.IGNORECASE,
)

_LEADING_WEAK_PUNCT_RE = re.compile(r"^[，,、；;：:]+")

_HALLUCINATION_SUBSTRINGS = (
    "以下是B站虚拟偶像",
    "以下为B站虚拟偶像",
    "请不吝点赞 订阅 转发",
    "感谢收看本期视频",
    "字幕由",
    "Amara.org",
    "当前主播：",
    "枝江、枝江娱乐",
    "小心思、嘉心糖、顶碗人",
    "贝极星、奶淇琳、小海诺",
    "心球仪、小作文、二创",
)

_NON_ALNUM_CJK_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
_CONTEXT_TERM_SPLIT_RE = re.compile(r"[、，,;；:：\s]+")

_REPEAT_CHAR_RE = re.compile(r"(.)\1{13,}")
_REPEAT_PHRASE_RE = re.compile(r"(.{2,6}?)\1{7,}")
_EXTREME_REPEAT_CHAR_RE = re.compile(r"(.)\1{23,}")
_EXTREME_REPEAT_PHRASE_RE = re.compile(r"(.{2,6}?)\1{13,}")
_HARD_PUNCT_END = ("。", "！", "？", "!", "?")
_SOFT_PUNCT_END = ("，", ",", "、", "；", ";", "：", ":", "…")
_CLOSING_PUNCT_CHARS = frozenset("”’）》」』】])")
_PUNCT_OR_SPACE_RE = re.compile(
    r"^[\s\.,!?;:'\"`~@#$%^&*()_\-+=\[\]{}<>/\\|，。！？、；：（）【】《》“”‘’…—·♪♫～]+$"
)

_CUDA_DLLS_REGISTERED = False
_CUDA_REG_LOCK = threading.Lock()
_VAD_LOCK = threading.Lock()
_QWEN3_PATCH_LOCK = threading.Lock()
_OPENING_PUNCT_CHARS = frozenset("《（(“‘「『【[")


def _patch_qwen3_audio_encoder_attention_mask() -> bool:
    """修补 qwen-asr 0.0.6 在非 FlashAttention2（sdpa/eager）下遗漏音频窗口注意力掩码的上游 Bug.

    根因（QwenLM/Qwen3-ASR Issue #213 / PR #103）：
      Qwen3ASRAudioEncoder 定义了 _prepare_attention_mask(hidden_states, cu_seqlens)
      用于构造训练时的 8 秒分块对角注意力掩码（n_window_infer=800），但 forward() 中未调用它，
      直接把 attention_mask=None 传入 24 层编码器。sdpa / eager 会忽略 cu_seqlens，
      导致超过 8 秒的音频退化为全局注意力并严重破坏 ASR 识别与 ForcedAligner 对齐精度。
    """
    with _QWEN3_PATCH_LOCK:
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            from transformers.modeling_outputs import BaseModelOutput
            from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
                Qwen3ASRAudioEncoder,
                _get_feat_extract_output_lengths,
            )
        except Exception:
            return False

        orig_forward = Qwen3ASRAudioEncoder.forward
        if getattr(orig_forward, "_zhijiang_attn_mask_patched", False):
            return True

        try:
            src = inspect.getsource(orig_forward)
            if "_prepare_attention_mask" in src:
                return False
        except (OSError, TypeError):
            pass

        def _patched_audio_encoder_forward(
            self: Any,
            input_features: Any,
            feature_lens: Any = None,
            aftercnn_lens: Any = None,
        ) -> Any:
            aftercnn_lens = _get_feat_extract_output_lengths(feature_lens)
            chunk_num = torch.ceil(feature_lens / (self.n_window * 2)).long()

            chunk_lengths = torch.tensor(
                [self.n_window * 2] * chunk_num.sum(),
                dtype=torch.long,
                device=feature_lens.device,
            )
            tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
            chunk_lengths[tail_chunk_index] = feature_lens % (self.n_window * 2)
            chunk_lengths[chunk_lengths == 0] = self.n_window * 2

            chunk_list = input_features.T.split(chunk_lengths.tolist(), dim=0)
            padded_feature = nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)
            feature_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths)
            padded_mask_after_cnn = nn.utils.rnn.pad_sequence(
                [
                    torch.ones(length, dtype=torch.bool, device=padded_feature.device)
                    for length in feature_lens_after_cnn
                ],
                batch_first=True,
            )
            padded_feature = padded_feature.unsqueeze(1)
            padded_embeds = []
            for chunk in padded_feature.split(self.conv_chunksize, dim=0):
                padded_embed = F.gelu(self.conv2d1(chunk))
                padded_embed = F.gelu(self.conv2d2(padded_embed))
                padded_embed = F.gelu(self.conv2d3(padded_embed))
                padded_embeds.append(padded_embed)
            padded_embed = torch.cat(padded_embeds, dim=0)
            b, c, f, t = padded_embed.size()
            padded_embed = self.conv_out(
                padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
            )

            positional_embedding = (
                self.positional_embedding.positional_embedding[: padded_embed.shape[1], :]
                .unsqueeze(0)
                .to(padded_embed.dtype)
            )
            padded_embed = padded_embed + positional_embedding
            hidden_states = padded_embed[padded_mask_after_cnn]
            cu_chunk_lens = [0]
            window_aftercnn = padded_mask_after_cnn.shape[-1] * (
                self.n_window_infer // (self.n_window * 2)
            )
            for cnn_len in aftercnn_lens:
                cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
                remainder = cnn_len % window_aftercnn
                if remainder != 0:
                    cu_chunk_lens += [remainder]
            cu_seqlens = torch.tensor(
                cu_chunk_lens, device=aftercnn_lens.device
            ).cumsum(-1, dtype=torch.int32)
            # 超过单个 8s 窗口（len(cu_seqlens) > 2）时，在非 FA2 后端必须构造分块对角掩码
            attention_mask = (
                self._prepare_attention_mask(hidden_states, cu_seqlens)
                if len(cu_seqlens) > 2
                else None
            )

            for encoder_layer in self.layers:
                layer_outputs = encoder_layer(
                    hidden_states,
                    cu_seqlens,
                    attention_mask=attention_mask,
                )
                hidden_states = layer_outputs[0]

            hidden_states = self.ln_post(hidden_states)
            hidden_states = self.proj1(hidden_states)
            hidden_states = self.act(hidden_states)
            hidden_states = self.proj2(hidden_states)
            return BaseModelOutput(last_hidden_state=hidden_states)

        setattr(_patched_audio_encoder_forward, "_zhijiang_attn_mask_patched", True)
        Qwen3ASRAudioEncoder.forward = _patched_audio_encoder_forward
        return True


def is_qwen3_asr_available() -> bool:
    """检测当前 Python 环境是否已安装 qwen-asr 与 torch."""
    return (
        importlib.util.find_spec("qwen_asr") is not None
        and importlib.util.find_spec("torch") is not None
    )


def is_whisper_asr_available() -> bool:
    """检测当前 Python 环境是否已安装 faster-whisper."""
    return importlib.util.find_spec("faster_whisper") is not None


def normalize_asr_engine(engine: str) -> str:
    """将用户输入或配置中的引擎名规范化为 'qwen3' 或 'whisper'."""
    raw = str(engine or "auto").strip().lower()
    if raw in ("qwen3", "qwen3-asr", "qwen3_asr", "qwen"):
        return "qwen3"
    if raw in ("whisper", "faster-whisper", "faster_whisper"):
        return "whisper"
    if raw == "auto":
        return "qwen3" if is_qwen3_asr_available() else "whisper"
    raise ValueError(f"不支持的 ASR 引擎: {engine!r}，可选值：{SUPPORTED_ASR_ENGINES}")


def resolve_model_name(engine: str, model_name: Optional[str] = None) -> str:
    """按引擎类型解析最终模型名（支持留空/auto 与 Qwen3 简写别名如 1.7b / 0.6b）."""
    eff_engine = normalize_asr_engine(engine)
    raw = str(model_name or "").strip()
    if eff_engine == "qwen3":
        if not raw or raw.lower() == "auto":
            return DEFAULT_QWEN3_MODEL
        return QWEN3_MODEL_ALIASES.get(raw.lower(), raw)
    if not raw or raw.lower() == "auto":
        return DEFAULT_WHISPER_MODEL
    return raw


def resolve_asr_subtitle_lan(
    engine: str,
    model_name: Optional[str] = None,
    *,
    word_timestamps: bool = True,
) -> str:
    """生成写入 videos.subtitle_lan 的标准化标识（始终以 'asr-' 开头以兼容统计与增量同步）."""
    eff_engine = normalize_asr_engine(engine)
    resolved_model = resolve_model_name(eff_engine, model_name)
    if eff_engine == "whisper":
        return f"asr-v2-{resolved_model}" if word_timestamps else f"asr-{resolved_model}"

    tail = resolved_model.rstrip("/\\").split("/")[-1].split("\\")[-1].lower()
    for prefix in ("qwen3-asr-", "qwen3_asr_", "qwen3-"):
        if tail.startswith(prefix):
            tail = tail[len(prefix) :]
            break
    slug = re.sub(r"[^a-z0-9._-]+", "-", tail).strip("-") or "model"
    # v2 标识：已包含非 FA2 音频窗口注意力掩码修复与温和 Silero VAD，便于对旧版 asr-qwen3-* 断点续跑升级
    return f"asr-qwen3-v2-{slug}"


def resolve_asr_source(engine: str) -> str:
    """生成写入 subtitles.source 的来源标识."""
    eff_engine = normalize_asr_engine(engine)
    return "asr_qwen3" if eff_engine == "qwen3" else "asr_whisper"


def register_windows_cuda_dlls() -> List[str]:
    """在 Windows 下自动将 pip 安装的 nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL 目录加入加载路径."""
    global _CUDA_DLLS_REGISTERED
    added: List[str] = []
    with _CUDA_REG_LOCK:
        if _CUDA_DLLS_REGISTERED or sys.platform != "win32":
            return added

        candidate_roots = [
            Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",
            PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "nvidia",
        ]
        seen: set[str] = set()
        for root in candidate_roots:
            if not root.exists():
                continue
            for bin_dir in root.glob("*/bin"):
                p_str = str(bin_dir.resolve())
                if p_str in seen or not bin_dir.is_dir():
                    continue
                seen.add(p_str)
                try:
                    os.add_dll_directory(p_str)
                except (AttributeError, OSError):
                    pass
                if p_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = p_str + os.pathsep + os.environ.get("PATH", "")
                added.append(p_str)

        _CUDA_DLLS_REGISTERED = True
    return added


def _find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError("未找到 ffmpeg 可执行文件，请确认 ffmpeg 已加入系统 PATH。")


# 温和动态响度均衡（带 -36dB 静音门限 t=0.015 与 6x 增益封顶 m=6）：
# 拉平直播中“轻声/气声紧挨爆音大笑”的巨大音量差，同时绝不放大纯静音底噪或纯背景环境声
DEFAULT_ASR_AUDIO_FILTER = "dynaudnorm=f=150:g=11:p=0.9:m=6:t=0.015"


def convert_to_16k_wav(
    input_audio: Path,
    output_wav: Path,
    *,
    normalize_audio: bool = False,
    timeout: float = 600.0,
) -> Path:
    """用 FFmpeg 将 B 站 m4a/mp4 音频轨快速转为 16kHz 单声道 WAV.

    默认保持原始动态（不启用激进 dynaudnorm 压缩），避免在 3D 混响/炸麦/带伴奏演唱场景中放大底噪与失真；
    如需对极低音量老录播强制增益，可显式传入 normalize_audio=True。
    """
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_audio),
        "-vn",
    ]
    if normalize_audio:
        cmd.extend(["-af", DEFAULT_ASR_AUDIO_FILTER])
    cmd.extend(
        [
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
    )
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=max(30.0, float(timeout)),
        )
    except subprocess.TimeoutExpired as exc:
        if output_wav.exists():
            try:
                output_wav.unlink()
            except OSError:
                pass
        raise RuntimeError(f"FFmpeg 音频转码超时 (>{int(timeout)}s)") from exc
    if proc.returncode != 0 or not output_wav.exists() or output_wav.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg 音频转码失败: {proc.stderr.strip() or proc.stdout.strip()}")
    return output_wav


def _is_repetition_hallucination(text: str) -> bool:
    """判定是否为 ASR 解码器陷入死循环的复读幻觉，避免误杀直播口语正常叠词（如“别别别别别别”“讨厌讨厌讨厌讨厌讨厌”）."""
    raw = str(text or "")
    if not raw:
        return False
    if _EXTREME_REPEAT_CHAR_RE.search(raw) or _EXTREME_REPEAT_PHRASE_RE.search(raw):
        return True
    norm_t = _NON_ALNUM_CJK_RE.sub("", raw.lower())
    if not norm_t:
        return False
    total_len = len(norm_t)
    for pat in (_REPEAT_CHAR_RE, _REPEAT_PHRASE_RE):
        for m in pat.finditer(norm_t):
            if (m.end() - m.start()) / total_len >= 0.60:
                return True
    return False


def _is_whisper_hallucination(text: str) -> bool:
    for bad in _HALLUCINATION_SUBSTRINGS:
        if bad.lower() in text.lower():
            return True
    if _is_repetition_hallucination(text):
        return True
    return False


def _normalize_echo_text(text: str) -> str:
    return _NON_ALNUM_CJK_RE.sub("", str(text or "").lower())


def _is_qwen3_context_echo(text: str, context: str = "") -> bool:
    """检测 Qwen3-ASR 在静音/BGM/非中文片段下把 system context 热词或标题复读出来的幻觉."""
    raw = str(text or "").strip()
    if not raw:
        return True
    if _is_whisper_hallucination(raw):
        return True

    norm_t = _normalize_echo_text(raw)
    if len(norm_t) < 4:
        return False

    ctx_sources = [c for c in (str(context or "").strip(), DEFAULT_ZHIJIANG_QWEN3_CONTEXT) if c]
    for ctx in ctx_sources:
        norm_c = _normalize_echo_text(ctx)
        if not norm_c:
            continue

        # 1) 整段输出本身就是 context 的连续子串（>=8 有效字符，如 "小心思、嘉心糖、顶碗人、" 或标题复读）
        if len(norm_t) >= 8 and norm_t in norm_c:
            return True

        # 2) 最长连续公共子串命中（兼容首尾 1~2 字同音错字，如 "嘉人、贝拉、乃琳、向晚、心宜..."）
        match = difflib.SequenceMatcher(None, norm_t, norm_c, autojunk=False).find_longest_match(
            0, len(norm_t), 0, len(norm_c)
        )
        if match.size >= 12:
            return True
        if match.size >= 8 and (match.size / len(norm_t)) >= 0.70:
            return True

        # 3) 热词表词项密度与字符覆盖率检测（避免误伤正常口语提到多个成员/粉丝名）
        raw_terms = [t.strip() for t in _CONTEXT_TERM_SPLIT_RE.split(ctx) if t.strip()]
        seen_terms: set[str] = set()
        covered = [False] * len(norm_t)
        hit_count = 0
        for term in raw_terms:
            nt = _normalize_echo_text(term)
            if len(nt) < 2 or nt in seen_terms:
                continue
            seen_terms.add(nt)
            pos = norm_t.find(nt)
            if pos >= 0:
                hit_count += 1
                while pos >= 0:
                    for idx in range(pos, pos + len(nt)):
                        covered[idx] = True
                    pos = norm_t.find(nt, pos + 1)

        if hit_count >= 3:
            coverage = sum(covered) / len(norm_t)
            if (hit_count >= 4 and "、" in raw and coverage >= 0.70) or coverage >= 0.85:
                return True

    return False


_COMPAT_PUNCT_TABLE = str.maketrans(
    {
        "\ufffd": "",
        "﹔": "；",
        "﹖": "？",
        "﹗": "！",
        "﹐": "，",
        "﹒": "。",
        "｡": "。",
        "﹑": "、",
        "､": "、",
        "﹕": "：",
        "﹞": "）",
        "﹝": "（",
        "﹘": "—",
        "﹍": "",
        "﹎": "",
        "ﹴ": "",
        "﹧": "",
    }
)
_CLAUSE_HINT_RE = re.compile(
    r"(?=(?:就是|然后|但是|因为|所以|不过|其实|而且|如果|哈哈+|呜呜+|啊啊+|嗯嗯+|对对对|"
    r"不是|这个|那个|你们|我们|大家|感觉|觉得|好像|真的|可以|怎么|什么|为什么))"
)


def _sanitize_asr_text(text: str) -> str:
    cleaned = str(text or "").translate(_COMPAT_PUNCT_TABLE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _weighted_text_len(text: str) -> float:
    """按视觉/语速加权计长：中日韩及全角字符计 1.0，ASCII 字符计 0.45，避免英文短句被过早截断."""
    w = 0.0
    for ch in text:
        w += 0.45 if ord(ch) < 128 else 1.0
    return w


def _partition_clauses_balanced(clauses: List[str], max_weight: float) -> List[str]:
    """将按弱标点拆开的短子句均衡合并，避免贪心切出「23字 + 3字」残尾巴."""
    if not clauses:
        return []
    weights = [_weighted_text_len(c) for c in clauses]
    total_w = sum(weights)
    if total_w <= max_weight:
        return ["".join(clauses)]

    k = max(2, int(math.ceil(total_w / max_weight)))
    out: List[str] = []
    idx = 0
    n = len(clauses)
    rem_w = total_w
    rem_k = k

    while idx < n:
        if rem_k <= 1 or rem_w <= max_weight:
            out.append("".join(clauses[idx:]))
            break

        target = rem_w / rem_k
        acc_w = 0.0
        best_end = idx + 1
        best_diff = float("inf")
        j = idx
        while j < n:
            next_w = acc_w + weights[j]
            if j > idx and next_w > max_weight:
                break
            acc_w = next_w
            diff = abs(acc_w - target)
            if diff <= best_diff:
                best_diff = diff
                best_end = j + 1
            if acc_w >= target and (j + 1) < n:
                break
            j += 1

        out.append("".join(clauses[idx:best_end]))
        rem_w -= sum(weights[idx:best_end])
        rem_k = max(1, rem_k - 1)
        idx = best_end

    return out


def _destretch_token_span(
    spans: Sequence[Tuple[float, float]],
    *,
    max_single_sec: float = 1.2,
    cluster_gap_sec: float = 0.85,
) -> Tuple[float, float]:
    """修剪 ForcedAligner 在大片背景音/静音下将短句首尾字异常拉伸到数秒的时间戳."""
    cleaned: List[Tuple[float, float]] = []
    k = len(spans)
    for i, (s, e) in enumerate(spans):
        if e < s:
            e = s
        if (e - s) > max_single_sec:
            if k == 1:
                mid = 0.5 * (s + e)
                s, e = max(s, mid - 0.6), min(e, mid + 0.6)
            elif i == 0:
                s = max(s, e - 0.55)
            elif i == k - 1:
                e = min(e, s + 0.55)
            else:
                mid = 0.5 * (s + e)
                s, e = max(s, mid - 0.45), min(e, mid + 0.45)
        cleaned.append((s, e))

    raw_s = cleaned[0][0]
    raw_e = cleaned[-1][1]
    max_reasonable_dur = max(3.0, k * 0.75)
    if (raw_e - raw_s) <= max_reasonable_dur:
        return raw_s, raw_e

    clusters: List[List[Tuple[float, float]]] = [[cleaned[0]]]
    for item in cleaned[1:]:
        if (item[0] - clusters[-1][-1][1]) <= cluster_gap_sec:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    if len(clusters) > 1:
        best_cluster = max(
            clusters,
            key=lambda cl: (len(cl), -(cl[-1][1] - cl[0][0])),
        )
        raw_s = best_cluster[0][0]
        raw_e = best_cluster[-1][1]

    hard_cap = max(3.8, k * 1.0)
    if (raw_e - raw_s) > hard_cap:
        mid = 0.5 * (raw_s + raw_e)
        raw_s = max(raw_s, mid - 0.5 * hard_cap)
        raw_e = min(raw_e, mid + 0.5 * hard_cap)
    return raw_s, max(raw_e, raw_s + 0.25)


def build_qwen3_member_context(
    up_name: str = "",
    title: str = "",
    *,
    pub_date: str = "",
    scene_type: str = "",
) -> str:
    """按当前主播、标题、场次类型与日期动态裁剪 Qwen3 热词 Context.

    设计要点：
      - 将当前主播的姓名/昵称/粉丝名置于最前，获得最高注意力权重；
      - 团播/联动（标题命中或 scene_type 为 group/collab）自动补齐全部在役成员与粉丝名；
      - 仅在 2022-05-10 及之前老场次才注入“珈乐”，根除 2023~2026 场次句尾“珈乐。”幻觉泄露。
    """
    up = (up_name or "").strip()
    t = (title or "").strip()
    pd = (pub_date or "").strip()
    sc = (scene_type or "").strip().lower()
    include_jiale = bool(pd and pd <= _LEGACY_JIALE_CUTOFF_DATE)
    is_group = bool(
        not up
        or up not in MEMBER_QWEN3_CONTEXT
        or sc in ("group", "collab")
        or _GROUP_CONTEXT_TITLE_RE.search(t)
    )

    terms: List[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        tok = tok.strip()
        if tok and tok not in seen:
            seen.add(tok)
            terms.append(tok)

    if is_group:
        if up in MEMBER_QWEN3_CONTEXT:
            for tok in MEMBER_QWEN3_CONTEXT[up]:
                _add(tok)
        for tok in DEFAULT_ZHIJIANG_QWEN3_CONTEXT.split("、"):
            _add(tok)
        if t:
            for pat, extra_terms in TITLE_TRIGGERED_QWEN3_CONTEXT:
                if pat.search(t):
                    for tok in extra_terms:
                        _add(tok)
            for tok in _extract_dynamic_title_terms(t):
                _add(tok)
        if include_jiale:
            _add("珈乐")
            _add("皇珈骑士")
        return "、".join(terms)

    # 1) 优先置入当前主播热词（姓名/昵称/粉丝名）
    for tok in MEMBER_QWEN3_CONTEXT[up]:
        _add(tok)

    # 2) 若标题提及联动/双播搭档，一并补入搭档昵称与粉丝名；若命中特定游戏/动漫标题则按需注入专名
    if t:
        for member, m_terms in MEMBER_QWEN3_CONTEXT.items():
            if member == up:
                continue
            if any(alias in t for alias in m_terms):
                for tok in m_terms:
                    _add(tok)
        for pat, extra_terms in TITLE_TRIGGERED_QWEN3_CONTEXT:
            if pat.search(t):
                for tok in extra_terms:
                    _add(tok)
        for tok in _extract_dynamic_title_terms(t):
            _add(tok)

    # 3) 补齐共享基础词表（品牌 + 全体在役成员名 + 高频社区词）
    for tok in BASE_ZHIJIANG_QWEN3_CONTEXT.split("、"):
        _add(tok)

    if include_jiale:
        _add("珈乐")
        _add("皇珈骑士")

    return "、".join(terms)


def pick_qwen3_language_for_title(
    title: str = "",
    part_title: str = "",
    default_language: Optional[str] = "zh",
) -> Optional[str]:
    """歌回/外语/粤语/翻唱场次自动切换为多语种自适应识别，其余回放默认锁定中文."""
    if default_language is None:
        return None
    low = str(default_language).strip().lower()
    if not low or low == "auto":
        return None
    if _MULTILINGUAL_TITLE_RE.search(f"{title or ''} {part_title or ''}"):
        return None
    return default_language


def _split_long_unpunctuated(piece: str, max_chars: int = 22) -> List[str]:
    """对缺乏标点的中文口语长串按视觉权重与自然语意词边界做均衡软断句，不截断英文单词."""
    s = _LEADING_WEAK_PUNCT_RE.sub("", piece.strip()).strip()
    max_w = float(max_chars)
    if _weighted_text_len(s) <= max_w:
        return [s] if s else []

    out: List[str] = []
    while _weighted_text_len(s) > max_w:
        total_w = _weighted_text_len(s)
        target_half = total_w / max(2, int(math.ceil(total_w / max_w)))

        # 1) 优先找最接近均衡中点且在 [6.0, max_w] 区间内的口语连接词起点
        cut = -1
        best_diff = float("inf")
        for m in _CLAUSE_HINT_RE.finditer(s):
            pos = m.start()
            hw = _weighted_text_len(s[:pos])
            if 6.0 <= hw <= max_w:
                diff = abs(hw - target_half)
                if diff < best_diff:
                    best_diff = diff
                    cut = pos
            elif hw > max_w:
                break

        # 2) 次选：找最接近均衡中点且在 [6.0, max_w] 内的空格
        if cut < 0:
            best_sp_diff = float("inf")
            for idx_sp, ch in enumerate(s):
                if ch == " ":
                    hw = _weighted_text_len(s[:idx_sp])
                    if 6.0 <= hw <= max_w:
                        d = abs(hw - target_half)
                        if d < best_sp_diff:
                            best_sp_diff = d
                            cut = idx_sp

        # 3) 兜底：按权重推进到均衡切点，并避免截断连续英文/数字单词
        if cut < 0:
            acc_w = 0.0
            lim_w = min(max_w, max(10.0, target_half + 2.0))
            cut = len(s)
            for idx_c, ch in enumerate(s):
                acc_w += 0.45 if ord(ch) < 128 else 1.0
                if acc_w >= lim_w:
                    cut = idx_c + 1
                    break
            while (
                cut < len(s)
                and _weighted_text_len(s[:cut]) < max_w + 4.0
                and s[cut - 1].isascii()
                and s[cut - 1].isalnum()
                and s[cut].isascii()
                and s[cut].isalnum()
            ):
                cut += 1

        head = _LEADING_WEAK_PUNCT_RE.sub("", s[:cut].strip()).strip()
        if head:
            out.append(head)
        s = _LEADING_WEAK_PUNCT_RE.sub("", s[cut:].strip()).strip()
    if s:
        out.append(s)
    return out


def _split_text_proportionally(
    start_sec: float,
    end_sec: float,
    text: str,
    *,
    max_chars: int = 22,
) -> List[Tuple[float, float, str]]:
    """多级智能均衡断句：强标点 -> 弱标点均衡分块 -> 空格 -> 口语软边界，并按权重占比分配时间戳."""
    cleaned = _sanitize_asr_text(text)
    if not cleaned:
        return []
    max_w = float(max_chars)
    if _weighted_text_len(cleaned) <= max_w and (end_sec - start_sec) <= 6.5:
        return [(start_sec, end_sec, cleaned)]

    # 第 1 级：按句末强标点切分
    stage1 = [p.strip() for p in re.split(r"(?<=[。！？!?])", cleaned) if p.strip()]

    # 第 2 级：对仍超长的句子按弱标点均衡分块（避免贪心切出「23字 + 3字」残尾巴）
    stage2: List[str] = []
    for p in stage1:
        if _weighted_text_len(p) <= max_w:
            stage2.append(p)
        else:
            subs = [x.strip() for x in re.split(r"(?<=[，,、；;：:…])", p) if x.strip()]
            if len(subs) > 1:
                stage2.extend(_partition_clauses_balanced(subs, max_w))
            else:
                stage2.append(p)

    # 第 3 级：对仍超长的句子按多词空格切分（保留连续英文短语，不把纯英文按单词拆碎）
    stage3: List[str] = []
    for p in stage2:
        if _weighted_text_len(p) <= max_w:
            stage3.append(p)
        elif " " in p:
            tokens = [x.strip() for x in p.split(" ") if x.strip()]
            buf = ""
            for tok in tokens:
                sep = " " if (buf and buf[-1].isascii() and tok[0].isascii()) else ""
                cand = f"{buf}{sep}{tok}" if buf else tok
                if buf and _weighted_text_len(cand) > max_w:
                    stage3.append(buf)
                    buf = tok
                else:
                    buf = cand
            if buf:
                stage3.append(buf)
        else:
            stage3.append(p)

    # 第 4 级：对无标点超长口语串做加权均衡软断句
    stage4: List[str] = []
    for p in stage3:
        if _weighted_text_len(p) <= max_w + 4.0:
            stage4.append(p)
        else:
            stage4.extend(_split_long_unpunctuated(p, max_chars=max_chars))

    # 合并过短碎片（加权长度 < 4）到相邻短句（合并后不超过 max_w + 6）
    merged: List[str] = []
    for p in stage4:
        p = _LEADING_WEAK_PUNCT_RE.sub("", p.strip()).strip()
        if not p:
            continue
        if merged and _weighted_text_len(p) < 4.0 and (_weighted_text_len(merged[-1]) + _weighted_text_len(p)) <= (max_w + 6.0):
            merged[-1] += p
        elif merged and _weighted_text_len(merged[-1]) < 4.0 and (_weighted_text_len(merged[-1]) + _weighted_text_len(p)) <= (max_w + 6.0):
            merged[-1] += p
        else:
            merged.append(p)

    if len(merged) <= 1:
        return [(start_sec, end_sec, merged[0] if merged else cleaned)]

    total_w = sum(_weighted_text_len(x) for x in merged) or 1.0
    dur = max(0.0, end_sec - start_sec)
    out: List[Tuple[float, float, str]] = []
    cursor = start_sec
    for idx, piece in enumerate(merged):
        if idx == len(merged) - 1:
            seg_end = end_sec
        else:
            seg_end = cursor + dur * (_weighted_text_len(piece) / total_w)
        out.append((cursor, seg_end, piece))
        cursor = seg_end
    return out


def _group_timed_tokens_into_lines(
    tokens: Sequence[Tuple[float, float, str]],
    *,
    fallback_start: float,
    fallback_end: float,
    fallback_text: str,
    max_chars: int = 22,
    max_dur_sec: float = 5.5,
    pause_gap_sec: float = 0.45,
    destretch: bool = False,
) -> List[Tuple[float, float, str]]:
    """将带字/词级时间戳的 token 序列聚合成 2~6 秒的自然句级字幕（支持中英加权长度与去拉伸）."""
    if not tokens:
        return _split_text_proportionally(fallback_start, fallback_end, fallback_text, max_chars=max_chars)

    max_w = float(max_chars)
    lines: List[Tuple[float, float, str]] = []
    buf_text: List[str] = []
    buf_spans: List[Tuple[float, float]] = []
    cur_start: Optional[float] = None
    cur_end: float = fallback_start

    def flush() -> None:
        nonlocal buf_text, buf_spans, cur_start
        if buf_text and cur_start is not None:
            joined = _LEADING_WEAK_PUNCT_RE.sub("", _sanitize_asr_text("".join(buf_text))).strip()
            if joined:
                line_s, line_e = cur_start, cur_end
                if destretch and buf_spans:
                    line_s, line_e = _destretch_token_span(buf_spans)
                if _weighted_text_len(joined) > max_w + 4.0:
                    lines.extend(_split_text_proportionally(line_s, line_e, joined, max_chars=max_chars))
                else:
                    lines.append((line_s, line_e, joined))
        buf_text = []
        buf_spans = []
        cur_start = None

    for w_start, w_end, raw_tok in tokens:
        w_text = str(raw_tok or "")
        if not w_text:
            continue
        is_punct_only = bool(_PUNCT_OR_SPACE_RE.match(w_text))

        if (
            not is_punct_only
            and cur_start is not None
            and (w_start - cur_end) >= pause_gap_sec
            and _weighted_text_len("".join(buf_text).strip()) >= 4.0
        ):
            flush()

        if cur_start is None:
            if is_punct_only and not w_text.strip():
                continue
            cur_start = w_start
        buf_text.append(w_text)
        if not is_punct_only:
            buf_spans.append((w_start, max(w_start, w_end)))
        cur_end = max(cur_end, w_end)

        cur_joined = "".join(buf_text).strip()
        cur_w = _weighted_text_len(cur_joined)
        cur_dur = cur_end - cur_start

        if cur_joined.endswith(_HARD_PUNCT_END) and cur_w >= 4.0:
            flush()
        elif cur_joined.endswith(_SOFT_PUNCT_END) and (cur_w >= 10.0 or cur_dur >= 2.8):
            flush()
        elif (not is_punct_only) and (cur_w >= max_w or cur_dur >= max_dur_sec):
            flush()

    flush()
    return lines or _split_text_proportionally(fallback_start, fallback_end, fallback_text, max_chars=max_chars)


def _split_segment_into_lines(seg: Any) -> List[Tuple[float, float, str]]:
    """将 Whisper 语音段切分为 2~6 秒的句级字幕（有 word_timestamps 用词级，再由多级断句兜底）."""
    words = getattr(seg, "words", None) or []
    seg_start = float(seg.start)
    seg_end = float(seg.end)
    seg_text = str(seg.text or "")
    if not words:
        return _split_text_proportionally(seg_start, seg_end, seg_text)

    tokens: List[Tuple[float, float, str]] = []
    cur_end = seg_start
    for w in words:
        w_text = _sanitize_asr_text(str(getattr(w, "word", "") or ""))
        if not w_text:
            continue
        w_start = float(getattr(w, "start", cur_end))
        w_end = float(getattr(w, "end", w_start))
        tokens.append((w_start, max(w_start, w_end), w_text))
        cur_end = max(cur_end, w_end)

    return _group_timed_tokens_into_lines(
        tokens,
        fallback_start=seg_start,
        fallback_end=seg_end,
        fallback_text=seg_text,
    )


def _extract_qwen_align_items(
    raw_timestamps: Any,
    *,
    chunk_start: float,
    chunk_end: float,
) -> List[Tuple[str, float, float]]:
    """兼容不同版本 qwen-asr 的 ForcedAlignResult / 列表结构，提取绝对时间戳条目."""
    if raw_timestamps is None:
        return []

    raw_items: Any = getattr(raw_timestamps, "items", raw_timestamps)
    if callable(raw_items):
        raw_items = raw_timestamps

    if not isinstance(raw_items, (list, tuple)):
        try:
            raw_items = list(raw_items)
        except TypeError:
            return []

    # 某些版本会返回单元素嵌套列表 [[ForcedAlignItem, ...]]
    if len(raw_items) == 1 and isinstance(raw_items[0], (list, tuple)):
        raw_items = raw_items[0]

    extracted: List[Tuple[str, float, float]] = []
    for it in raw_items:
        if isinstance(it, dict):
            tok = str(it.get("text", "") or "")
            s_val = it.get("start_time", it.get("start", 0.0))
            e_val = it.get("end_time", it.get("end", s_val))
        else:
            tok = str(getattr(it, "text", "") or "")
            s_val = getattr(it, "start_time", getattr(it, "start", 0.0))
            e_val = getattr(it, "end_time", getattr(it, "end", s_val))
        tok = tok.strip()
        if not tok:
            continue
        try:
            s_abs = max(chunk_start, min(chunk_end, chunk_start + float(s_val)))
            e_abs = max(s_abs, min(chunk_end, chunk_start + float(e_val)))
        except (TypeError, ValueError):
            continue
        extracted.append((tok, s_abs, e_abs))
    return extracted


def _is_punct_or_space_char(ch: str) -> bool:
    return bool(_PUNCT_OR_SPACE_RE.match(ch))


def _token_content_weight(toks: Sequence[Tuple[float, float, str]]) -> float:
    """计算 token 序列中有效文字（不含纯标点/空格）的加权长度."""
    w = 0.0
    for _, _, t in toks:
        for ch in t:
            if not _is_punct_or_space_char(ch):
                w += 0.45 if ord(ch) < 128 else 1.0
    return w


def _token_ends_with_punct(text: str, puncts: Tuple[str, ...]) -> bool:
    s = text.rstrip()
    while s and s[-1] in _CLOSING_PUNCT_CHARS:
        s = s[:-1].rstrip()
    return bool(s) and s.endswith(puncts)


def _split_clause_tokens_balanced(
    toks: List[Tuple[float, float, str]],
    *,
    max_w: float,
    min_side_w: float = 4.0,
) -> List[List[Tuple[float, float, str]]]:
    """对无内部标点的超长 token 串做均衡切分（优先较大停顿/口语连接词/空格，严禁切出 1~3 字残尾）."""
    total_w = _token_content_weight(toks)
    if total_w <= max_w + 4.0 or len(toks) <= 2:
        return [toks]

    k = max(2, int(math.ceil(total_w / max_w)))
    out: List[List[Tuple[float, float, str]]] = []
    cur = toks
    rem_k = k

    while cur:
        rem_w = _token_content_weight(cur)
        if rem_k <= 1 or rem_w <= max_w + 4.0 or len(cur) <= 2:
            out.append(cur)
            break

        target = rem_w / rem_k
        # 计算前缀权重与字符位置，寻找最接近 target 且左右均 >= min_side_w 的切点
        prefix_w: List[float] = [0.0]
        for _, _, t in cur:
            w_tok = sum(0.45 if ord(c) < 128 else 1.0 for c in t if not _is_punct_or_space_char(c))
            prefix_w.append(prefix_w[-1] + w_tok)

        valid_cuts = [
            idx
            for idx in range(1, len(cur))
            if prefix_w[idx] >= min_side_w and (rem_w - prefix_w[idx]) >= min_side_w
        ]
        if not valid_cuts:
            out.append(cur)
            break

        # 评分：基础偏离 |prefix_w - target|，若有自然停顿 / 口语连接词 / 空格给予奖励
        best_cut = valid_cuts[0]
        best_score = float("inf")
        for idx in valid_cuts:
            lw = prefix_w[idx]
            if lw > max_w + 3.0 and any(prefix_w[c] <= max_w + 1.0 for c in valid_cuts):
                continue
            score = abs(lw - target)
            gap = cur[idx][0] - cur[idx - 1][1]
            if gap >= 0.25:
                score -= min(4.0, gap * 5.0)
            if cur[idx - 1][2].endswith(" ") or cur[idx][2].startswith(" "):
                score -= 1.8
            next_pair = "".join(t for _, _, t in cur[idx : idx + 3])
            if _CLAUSE_HINT_RE.match(next_pair):
                score -= 2.2
            if score < best_score:
                best_score = score
                best_cut = idx

        out.append(cur[:best_cut])
        cur = cur[best_cut:]
        rem_k = max(1, rem_k - 1)

    return out


def _segment_qwen_aligned_tokens(
    tokens: Sequence[Tuple[float, float, str]],
    *,
    fallback_start: float,
    fallback_end: float,
    fallback_text: str,
    max_chars: int = 22,
    max_dur_sec: float = 6.5,
    weak_pause_sec: float = 0.50,
    unpunct_pause_sec: float = 0.60,
    min_side_w: float = 4.0,
) -> List[Tuple[float, float, str]]:
    """标点优先的 Qwen3 + ForcedAligner 断句融合：严禁在无标点词中或句末 1~3 字处强行断开."""
    if not tokens:
        return _split_text_proportionally(fallback_start, fallback_end, fallback_text, max_chars=max_chars)

    max_w = float(max_chars)
    tok_list = list(tokens)

    # 1) 第 1 级：严格按句末强标点（。！？!?）切出完整句子
    sentences: List[List[Tuple[float, float, str]]] = []
    cur_sent: List[Tuple[float, float, str]] = []
    for tok in tok_list:
        cur_sent.append(tok)
        if _token_ends_with_punct(tok[2], _HARD_PUNCT_END):
            sentences.append(cur_sent)
            cur_sent = []
    if cur_sent:
        sentences.append(cur_sent)

    # 2) 第 2 级：句子内部仅在弱标点（，、；：…）处按真实停顿或超长均衡分块
    line_token_groups: List[List[Tuple[float, float, str]]] = []
    for sent in sentences:
        # 切出弱标点子句列表
        clauses: List[List[Tuple[float, float, str]]] = []
        cur_cl: List[Tuple[float, float, str]] = []
        for tok in sent:
            cur_cl.append(tok)
            if _token_ends_with_punct(tok[2], _SOFT_PUNCT_END):
                clauses.append(cur_cl)
                cur_cl = []
        if cur_cl:
            clauses.append(cur_cl)

        # 按弱标点处的显著停顿（>= weak_pause_sec 且两侧均 >= min_side_w）先拆出自然停顿组
        clause_groups: List[List[List[Tuple[float, float, str]]]] = []
        if len(clauses) > 1:
            cl_weights = [_token_content_weight(c) for c in clauses]
            cur_grp: List[List[Tuple[float, float, str]]] = [clauses[0]]
            left_w = cl_weights[0]
            rem_w = sum(cl_weights[1:])
            for idx_c in range(1, len(clauses)):
                gap = clauses[idx_c][0][0] - cur_grp[-1][-1][1]
                if gap >= weak_pause_sec and left_w >= min_side_w and rem_w >= min_side_w:
                    clause_groups.append(cur_grp)
                    cur_grp = [clauses[idx_c]]
                    left_w = cl_weights[idx_c]
                else:
                    cur_grp.append(clauses[idx_c])
                    left_w += cl_weights[idx_c]
                rem_w -= cl_weights[idx_c]
            clause_groups.append(cur_grp)
        else:
            clause_groups = [clauses]

        # 对仍超长（> max_w + 4）或超长时（> max_dur_sec 且 >= 12 字）的弱标点组做均衡分块
        for grp in clause_groups:
            flat_grp = [t for cl in grp for t in cl]
            grp_w = _token_content_weight(flat_grp)
            grp_dur = max(0.0, flat_grp[-1][1] - flat_grp[0][0]) if flat_grp else 0.0
            if len(grp) > 1 and (grp_w > max_w + 4.0 or (grp_dur > max_dur_sec and grp_w >= 12.0)):
                cl_w = [_token_content_weight(c) for c in grp]
                total_gw = sum(cl_w)
                k = max(2, int(math.ceil(total_gw / max_w)))
                idx_g = 0
                n_g = len(grp)
                rem_gw = total_gw
                rem_gk = k
                while idx_g < n_g:
                    if rem_gk <= 1 or rem_gw <= max_w + 4.0:
                        line_token_groups.append([t for cl in grp[idx_g:] for t in cl])
                        break
                    target = rem_gw / rem_gk
                    acc = 0.0
                    best_end = idx_g + 1
                    best_diff = float("inf")
                    j = idx_g
                    while j < n_g:
                        nxt = acc + cl_w[j]
                        if j > idx_g and nxt > max_w + 2.0:
                            break
                        acc = nxt
                        diff = abs(acc - target)
                        # 避免最后一块只剩 < min_side_w 的残尾巴
                        tail_after = rem_gw - acc
                        if tail_after > 0 and tail_after < min_side_w and (j + 1) < n_g:
                            j += 1
                            continue
                        if diff <= best_diff:
                            best_diff = diff
                            best_end = j + 1
                        if acc >= target and (j + 1) < n_g:
                            break
                        j += 1
                    line_token_groups.append([t for cl in grp[idx_g:best_end] for t in cl])
                    rem_gw -= sum(cl_w[idx_g:best_end])
                    rem_gk = max(1, rem_gk - 1)
                    idx_g = best_end
            else:
                line_token_groups.append(flat_grp)

    # 3) 第 3 级：处理无内部标点的长片段（仅在距离前后标点均 >= min_side_w 且停顿 >= unpunct_pause_sec 时才允许词间切分）
    refined_groups: List[List[Tuple[float, float, str]]] = []
    for grp in line_token_groups:
        if not grp:
            continue
        sub_parts: List[List[Tuple[float, float, str]]] = []
        tok_w = [
            sum(0.45 if ord(c) < 128 else 1.0 for c in t if not _is_punct_or_space_char(c))
            for _, _, t in grp
        ]
        # 预计算每个位置距离上一个标点（或段首）与下一个标点（或段尾）的有效字重，
        # 彻底杜绝在逗号/句号前 1~3 字（如 “我看不下去 | 了，救命啊！” / “下水道老 | 鼠啊！”）处被强行断开
        n_tok = len(grp)
        dist_from_punct = [0.0] * (n_tok + 1)
        acc_p = 0.0
        for i in range(n_tok):
            dist_from_punct[i] = acc_p
            acc_p += tok_w[i]
            if _token_ends_with_punct(grp[i][2], _SOFT_PUNCT_END) or _token_ends_with_punct(
                grp[i][2], _HARD_PUNCT_END
            ):
                acc_p = 0.0
        dist_from_punct[n_tok] = acc_p

        dist_to_punct = [0.0] * (n_tok + 1)
        acc_r = 0.0
        for i in range(n_tok - 1, -1, -1):
            if _token_ends_with_punct(grp[i][2], _SOFT_PUNCT_END) or _token_ends_with_punct(
                grp[i][2], _HARD_PUNCT_END
            ):
                acc_r = tok_w[i]
            else:
                acc_r += tok_w[i]
            dist_to_punct[i] = acc_r

        seg_start_idx = 0
        left_acc = 0.0
        rem_acc = sum(tok_w)
        for i in range(n_tok):
            if i > seg_start_idx:
                gap = grp[i][0] - grp[i - 1][1]
                prev_is_punct = _token_ends_with_punct(
                    grp[i - 1][2], _SOFT_PUNCT_END
                ) or _token_ends_with_punct(grp[i - 1][2], _HARD_PUNCT_END)
                clause_left_ok = prev_is_punct or dist_from_punct[i] >= min_side_w
                clause_right_ok = dist_to_punct[i] >= min_side_w
                if (
                    gap >= unpunct_pause_sec
                    and left_acc >= min_side_w
                    and rem_acc >= min_side_w
                    and clause_left_ok
                    and clause_right_ok
                ):
                    sub_parts.append(grp[seg_start_idx:i])
                    seg_start_idx = i
                    left_acc = 0.0
            left_acc += tok_w[i]
            rem_acc -= tok_w[i]
        sub_parts.append(grp[seg_start_idx:])

        for sp in sub_parts:
            refined_groups.extend(_split_clause_tokens_balanced(sp, max_w=max_w, min_side_w=min_side_w))

    # 4) 第 4 级：由每组对齐 token 计算去拉伸时间戳并生成文本行
    raw_lines: List[Tuple[float, float, str, float]] = []
    for grp in refined_groups:
        joined = _LEADING_WEAK_PUNCT_RE.sub("", _sanitize_asr_text("".join(t for _, _, t in grp))).strip()
        if not joined:
            continue
        spans = [
            (s, max(s, e))
            for s, e, t in grp
            if not _PUNCT_OR_SPACE_RE.match(t)
        ]
        if spans:
            ls, le = _destretch_token_span(spans)
        else:
            ls, le = grp[0][0], max(grp[0][0], grp[-1][1])
        cw = _token_content_weight(grp)
        raw_lines.append((ls, le, joined, cw))

    # 5) 第 5 级：吸附紧邻的 1~2 字孤立尾片（如 "这。" / "了。" / "上。"），彻底消除单字独立成行
    merged_lines: List[Tuple[float, float, str, float]] = []
    for ls, le, txt, cw in raw_lines:
        if (
            merged_lines
            and cw <= 2.5
            and (ls - merged_lines[-1][1]) <= 0.55
            and (merged_lines[-1][3] + cw) <= (max_w + 4.0)
            and (le - merged_lines[-1][0]) <= (max_dur_sec + 1.5)
        ):
            ps, pe, ptxt, pcw = merged_lines[-1]
            sep = " " if (ptxt and ptxt[-1].isascii() and txt[0].isascii()) else ""
            merged_lines[-1] = (ps, max(pe, le), f"{ptxt}{sep}{txt}", pcw + cw)
        elif (
            merged_lines
            and merged_lines[-1][3] <= 2.0
            and (ls - merged_lines[-1][1]) <= 0.45
            and (merged_lines[-1][3] + cw) <= (max_w + 4.0)
            and (le - merged_lines[-1][0]) <= (max_dur_sec + 1.5)
        ):
            ps, pe, ptxt, pcw = merged_lines[-1]
            sep = " " if (ptxt and ptxt[-1].isascii() and txt[0].isascii()) else ""
            merged_lines[-1] = (ps, max(pe, le), f"{ptxt}{sep}{txt}", pcw + cw)
        else:
            merged_lines.append((ls, le, txt, cw))

    # 6) 第 6 级：紧邻极短重复呼喊折叠（如连续 10+ 条 0.08s 的 "救救我！"），防止 ForcedAligner 产生重叠微短碎片风暴
    collapsed_lines: List[Tuple[float, float, str, float, str]] = []
    for ls, le, txt, cw in merged_lines:
        unit_key = _NON_ALNUM_CJK_RE.sub("", txt.lower())
        if (
            collapsed_lines
            and unit_key
            and cw <= 4.0
            and collapsed_lines[-1][4] == unit_key
            and (ls - collapsed_lines[-1][1]) <= 0.45
            and (collapsed_lines[-1][3] + cw) <= (max_w + 4.0)
            and (max(collapsed_lines[-1][1], le) - collapsed_lines[-1][0]) <= 4.5
        ):
            ps, pe, ptxt, pcw, pkey = collapsed_lines[-1]
            sep = " " if (ptxt and ptxt[-1].isascii() and txt[0].isascii()) else ""
            collapsed_lines[-1] = (ps, max(pe, le), f"{ptxt}{sep}{txt}", pcw + cw, pkey)
        else:
            collapsed_lines.append((ls, le, txt, cw, unit_key))

    out = [(ls, le, txt) for ls, le, txt, _, _ in collapsed_lines]
    return out or _split_text_proportionally(fallback_start, fallback_end, fallback_text, max_chars=max_chars)


def _align_text_with_qwen_timestamps(
    raw_text: str,
    raw_timestamps: Any,
    *,
    chunk_start: float,
    chunk_end: float,
    max_chars: int = 22,
) -> List[Tuple[float, float, str]]:
    """将 Qwen3-ASR 带标点输出文本与 ForcedAligner 字/词级时间戳融合，生成自然断句字幕."""
    cleaned = _sanitize_asr_text(raw_text)
    if not cleaned:
        return []

    aligned_items = _extract_qwen_align_items(
        raw_timestamps,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
    )
    if not aligned_items:
        return _split_text_proportionally(chunk_start, chunk_end, cleaned, max_chars=max_chars)

    # 展开 ForcedAligner 的非标点字符流及其起止时间，用于把标点无损挂回精准时间轴
    align_chars: List[Tuple[str, float, float]] = []
    for tok, s_abs, e_abs in aligned_items:
        norm_chars = [c.lower() for c in tok if not _is_punct_or_space_char(c)]
        if not norm_chars:
            continue
        n = len(norm_chars)
        dur = max(0.0, e_abs - s_abs)
        for i, ch in enumerate(norm_chars):
            cs = s_abs + dur * (i / n)
            ce = s_abs + dur * ((i + 1) / n)
            align_chars.append((ch, cs, ce))

    if not align_chars:
        return _split_text_proportionally(chunk_start, chunk_end, cleaned, max_chars=max_chars)

    # 扫描带标点原文，按字/连续英文单词生成 timed tokens
    tokens: List[Tuple[float, float, str]] = []
    a_idx = 0
    a_len = len(align_chars)
    last_time = align_chars[0][1]
    matched_chars = 0
    total_content_chars = 0

    # 将原文切分成：连续 ASCII 字母数字单词（含英文缩写如 don't / I'm）| 单个中文字符 | 单个标点/空格
    units = re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*|.", cleaned)
    pending_prefix = ""
    for unit in units:
        if all(_is_punct_or_space_char(c) for c in unit):
            if unit in _OPENING_PUNCT_CHARS:
                pending_prefix += unit
            elif tokens:
                ps, pe, pt = tokens[-1]
                tokens[-1] = (ps, pe, pt + unit)
            else:
                pending_prefix += unit
            continue

        unit_norm = [c.lower() for c in unit if not _is_punct_or_space_char(c)]
        total_content_chars += len(unit_norm)
        u_start: Optional[float] = None
        u_end: Optional[float] = None

        for ch in unit_norm:
            found = -1
            look_end = min(a_len, a_idx + 10)
            for j in range(a_idx, look_end):
                if align_chars[j][0] == ch:
                    found = j
                    break
            if found >= 0:
                _, cs, ce = align_chars[found]
                if u_start is None:
                    u_start = cs
                u_end = ce
                last_time = ce
                a_idx = found + 1
                matched_chars += 1

        if u_start is None:
            # 偶发数字/同音规整差异（如 "2" vs "二"），用当前游标时间线性插值
            if a_idx < a_len:
                u_start = align_chars[a_idx][1]
                u_end = align_chars[a_idx][2]
                last_time = u_end
            else:
                u_start = last_time
                u_end = min(chunk_end, last_time + 0.12)
                last_time = u_end
        assert u_end is not None
        out_unit = f"{pending_prefix}{unit}" if pending_prefix else unit
        pending_prefix = ""
        tokens.append((u_start, max(u_start, u_end), out_unit))

    if pending_prefix:
        if tokens:
            ps, pe, pt = tokens[-1]
            tokens[-1] = (ps, pe, pt + pending_prefix)
        else:
            tokens.append((last_time, last_time, pending_prefix))

    # 若文本与对齐项匹配率过低（<40%），安全退回按字符占比分配，绝不产出错乱时间轴
    if total_content_chars > 0 and (matched_chars / total_content_chars) < 0.40:
        return _split_text_proportionally(chunk_start, chunk_end, cleaned, max_chars=max_chars)

    return _segment_qwen_aligned_tokens(
        tokens,
        fallback_start=chunk_start,
        fallback_end=chunk_end,
        fallback_text=cleaned,
        max_chars=max_chars,
    )


def _split_span_by_energy_valley(
    audio: Any,
    start_sample: int,
    end_sample: int,
    sample_rate: int,
    max_chunk_sec: float,
) -> List[Tuple[int, int]]:
    """对超出 max_chunk_sec 的连续音频片段，在目标长度附近寻找能量最低谷处切分，避免截断字词."""
    import numpy as np

    max_samples = int(max_chunk_sec * sample_rate)
    if (end_sample - start_sample) <= max_samples:
        return [(start_sample, end_sample)]

    spans: List[Tuple[int, int]] = []
    cur = start_sample
    win = max(160, int(0.05 * sample_rate))  # 50ms 能量窗
    search_back = int(min(8.0, max_chunk_sec * 0.35) * sample_rate)

    while (end_sample - cur) > max_samples:
        ideal = cur + max_samples
        lo = max(cur + int(max_samples * 0.55), ideal - search_back)
        hi = min(end_sample - win, ideal)
        if hi <= lo:
            cut = ideal
        else:
            seg = audio[lo:hi]
            n_frames = len(seg) // win
            if n_frames <= 1:
                cut = ideal
            else:
                frames = seg[: n_frames * win].reshape(n_frames, win)
                rms = np.sqrt(np.mean(frames * frames, axis=1))
                best_frame = int(np.argmin(rms))
                cut = lo + best_frame * win + win // 2
        spans.append((cur, cut))
        cur = cut

    if end_sample > cur:
        spans.append((cur, end_sample))
    return spans


def segment_audio_for_qwen3(
    audio: Any,
    *,
    sample_rate: int = 16000,
    max_chunk_sec: float = 30.0,
    max_gap_merge_sec: float = 1.5,
    pad_sec: float = 0.50,
    vad_threshold: float = 0.20,
    vad_neg_threshold: float = 0.12,
    min_silence_duration_ms: int = 550,
    use_silero_vad: bool = True,
) -> List[Tuple[float, float, Any]]:
    """将长直播音频按自然停顿切分为 <= max_chunk_sec 的语音块（优先温和 Silero VAD，缺省退化为能量 VAD）.

    说明：
      1. Qwen3-ForcedAligner-0.6B 单次对齐上限为 300s，控制在 20~30s 兼顾上下文语境与 12GB 显存安全；
      2. 直播音频普遍带游戏/电影 BGM 与轻声句尾，Silero VAD 阈值放宽至 0.20/0.12 + 500ms 前后留白，
         避免默认 0.50 阈值将句首/句尾音节截断或漏检整段轻声对话。
    """
    import numpy as np

    total_samples = int(len(audio))
    if total_samples <= 0:
        return []

    eff_max_sec = max(8.0, min(240.0, float(max_chunk_sec)))
    pad_samples = int(pad_sec * sample_rate)
    raw_spans: List[Tuple[int, int]] = []

    if use_silero_vad:
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            vad_opts = VadOptions(
                threshold=float(vad_threshold),
                neg_threshold=float(vad_neg_threshold),
                min_silence_duration_ms=int(min_silence_duration_ms),
                speech_pad_ms=int(pad_sec * 1000),
                max_speech_duration_s=eff_max_sec,
            )
            ts_list = get_speech_timestamps(audio, vad_options=vad_opts, sampling_rate=sample_rate)
            for t in ts_list:
                s = max(0, int(t["start"]))
                e = min(total_samples, int(t["end"]))
                if e > s:
                    raw_spans.append((s, e))
            if raw_spans:
                rescued_spans = _rescue_high_energy_gaps_in_block(
                    audio,
                    raw_spans,
                    sample_rate=sample_rate,
                    max_chunk_sec=eff_max_sec,
                )
                if rescued_spans:
                    raw_spans.extend(rescued_spans)
                    raw_spans.sort()
        except Exception:
            raw_spans = []

    # 兜底：无 faster-whisper 时使用纯 NumPy 自适应能量 VAD 检测语音区间
    if not raw_spans:
        frame_len = int(0.05 * sample_rate)  # 50ms
        n_frames = total_samples // frame_len
        if n_frames <= 0:
            return [(0.0, total_samples / sample_rate, audio)]
        frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        noise_floor = float(np.percentile(rms, 10))
        peak = float(np.percentile(rms, 95))
        if peak < 1e-4:
            return []
        if noise_floor >= peak * 0.5:
            # 持续高能量音频（连续说话或强 BGM 无大片静默）：整段送入能量谷值切分
            raw_spans.append((0, total_samples))
        else:
            threshold = min(peak * 0.35, max(noise_floor * 2.0, peak * 0.06, 0.003))
            active = rms >= threshold

            in_seg = False
            seg_s = 0
            min_sil_frames = max(1, int(0.45 / 0.05))
            sil_run = 0
            for idx, is_act in enumerate(active):
                if is_act:
                    if not in_seg:
                        seg_s = idx
                        in_seg = True
                    sil_run = 0
                elif in_seg:
                    sil_run += 1
                    if sil_run >= min_sil_frames:
                        seg_e = idx - sil_run + 1
                        s_smp = max(0, seg_s * frame_len - pad_samples)
                        e_smp = min(total_samples, seg_e * frame_len + pad_samples)
                        if e_smp > s_smp:
                            raw_spans.append((s_smp, e_smp))
                        in_seg = False
                        sil_run = 0
            if in_seg:
                s_smp = max(0, seg_s * frame_len - pad_samples)
                e_smp = min(total_samples, n_frames * frame_len + pad_samples)
                if e_smp > s_smp:
                    raw_spans.append((s_smp, e_smp))

    if not raw_spans:
        return []

    # 合并间隔 <= max_gap_merge_sec 且总长 <= eff_max_sec 的相邻语音段，保持对话上下文连贯
    max_samples = int(eff_max_sec * sample_rate)
    max_gap_samples = int(max_gap_merge_sec * sample_rate)
    merged: List[Tuple[int, int]] = []
    for s, e in raw_spans:
        if not merged:
            merged.append((s, e))
            continue
        ps, pe = merged[-1]
        if (s - pe) <= max_gap_samples and (e - ps) <= max_samples:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    # 对仍超过 eff_max_sec 的超长连续段按能量谷值切分
    final_chunks: List[Tuple[float, float, Any]] = []
    min_samples = int(0.18 * sample_rate)
    for s, e in merged:
        for cs, ce in _split_span_by_energy_valley(audio, s, e, sample_rate, eff_max_sec):
            if (ce - cs) < min_samples and len(merged) > 1:
                continue
            final_chunks.append((cs / sample_rate, ce / sample_rate, audio[cs:ce]))

    return final_chunks


def load_16k_wav_as_float32(wav_path: Path) -> Any:
    """用标准库 wave + numpy 读取 16kHz 单声道 PCM WAV 为 float32 数组（原地缩放减半峰值内存）."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getframerate() != 16000 or wf.getsampwidth() != 2:
            raise RuntimeError(
                f"WAV 格式不符合 16kHz/mono/16bit: ch={wf.getnchannels()} sr={wf.getframerate()} sw={wf.getsampwidth()}"
            )
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    del raw
    arr *= np.float32(1.0 / 32768.0)
    return arr


def _format_exc_brief(exc: BaseException) -> str:
    msg = str(exc).strip()
    name = type(exc).__name__
    if not msg:
        return name
    if msg.startswith(f"{name}:"):
        return msg
    return f"{name}: {msg}"


def _rescue_high_energy_gaps_in_block(
    block_arr: Any,
    silero_spans: List[Tuple[int, int]],
    *,
    sample_rate: int = 16000,
    max_chunk_sec: float = 30.0,
    min_gap_sec: float = 8.0,
    rms_threshold: float = 0.018,
    min_active_ratio: float = 0.25,
) -> List[Tuple[int, int]]:
    """补捞被 Silero VAD 整段吞掉的高能量歌声/带伴奏人声空窗（仅作用于 >=8s 的长空白，不影响正常口语停顿）."""
    import numpy as np

    total_samples = int(len(block_arr))
    if total_samples <= 0 or not silero_spans:
        return []

    min_gap_samples = int(min_gap_sec * sample_rate)
    gaps: List[Tuple[int, int]] = []
    prev_end = 0
    for s, e in sorted(silero_spans):
        if (s - prev_end) >= min_gap_samples:
            gaps.append((prev_end, s))
        prev_end = max(prev_end, e)
    if (total_samples - prev_end) >= min_gap_samples:
        gaps.append((prev_end, total_samples))

    if not gaps:
        return []

    rescued: List[Tuple[int, int]] = []
    frame_len = max(160, int(0.10 * sample_rate))  # 100ms 能量窗
    merge_gap_frames = 20  # 合并 <= 2.0s 短间奏/换气
    min_run_frames = 15  # 忽略 < 1.5s 零星瞬态声响
    rescue_chunk_sec = min(20.0, max(8.0, float(max_chunk_sec)))
    min_chunk_samples = int(1.0 * sample_rate)

    for gs, ge in gaps:
        seg = block_arr[gs:ge]
        n_frames = len(seg) // frame_len
        if n_frames < 10:
            continue
        frames = seg[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        active = rms >= float(rms_threshold)
        if float(np.mean(active)) < float(min_active_ratio):
            continue

        runs: List[Tuple[int, int]] = []
        in_run = False
        run_s = 0
        for idx, is_act in enumerate(active):
            if is_act and not in_run:
                run_s = idx
                in_run = True
            elif not is_act and in_run:
                runs.append((run_s, idx))
                in_run = False
        if in_run:
            runs.append((run_s, n_frames))

        merged_runs: List[Tuple[int, int]] = []
        for rs, re_idx in runs:
            if merged_runs and (rs - merged_runs[-1][1]) <= merge_gap_frames:
                merged_runs[-1] = (merged_runs[-1][0], re_idx)
            else:
                merged_runs.append((rs, re_idx))

        for rs, re_idx in merged_runs:
            if (re_idx - rs) < min_run_frames:
                continue
            sub_s = gs + rs * frame_len
            sub_e = min(ge, gs + re_idx * frame_len)
            for cs, ce in _split_span_by_energy_valley(
                block_arr, sub_s, sub_e, sample_rate, rescue_chunk_sec
            ):
                if (ce - cs) >= min_chunk_samples:
                    rescued.append((cs, ce))
    return rescued


def _detect_speech_spans_in_block(
    block_arr: Any,
    *,
    sample_rate: int = 16000,
    max_chunk_sec: float = 30.0,
    pad_sec: float = 0.50,
    vad_threshold: float = 0.20,
    vad_neg_threshold: float = 0.12,
    min_silence_duration_ms: int = 550,
    use_silero_vad: bool = True,
) -> List[Tuple[int, int]]:
    """对单个 5 分钟以内的音频块执行 Silero VAD（缺失时回退自适应能量 VAD），返回块内样本区间."""
    import numpy as np

    total_samples = int(len(block_arr))
    if total_samples <= 0:
        return []

    eff_max_sec = max(8.0, min(240.0, float(max_chunk_sec)))
    pad_samples = int(pad_sec * sample_rate)
    raw_spans: List[Tuple[int, int]] = []

    if use_silero_vad:
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            vad_opts = VadOptions(
                threshold=float(vad_threshold),
                neg_threshold=float(vad_neg_threshold),
                min_silence_duration_ms=int(min_silence_duration_ms),
                speech_pad_ms=int(pad_sec * 1000),
                max_speech_duration_s=eff_max_sec,
            )
            ts_list = get_speech_timestamps(block_arr, vad_options=vad_opts, sampling_rate=sample_rate)
            for t in ts_list:
                s = max(0, int(t["start"]))
                e = min(total_samples, int(t["end"]))
                if e > s:
                    raw_spans.append((s, e))
            if raw_spans:
                rescued_spans = _rescue_high_energy_gaps_in_block(
                    block_arr,
                    raw_spans,
                    sample_rate=sample_rate,
                    max_chunk_sec=eff_max_sec,
                )
                if rescued_spans:
                    raw_spans.extend(rescued_spans)
                    raw_spans.sort()
        except Exception:
            raw_spans = []

    if not raw_spans:
        frame_len = int(0.05 * sample_rate)
        n_frames = total_samples // frame_len
        if n_frames <= 0:
            return [(0, total_samples)]
        frames = block_arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        noise_floor = float(np.percentile(rms, 10))
        peak = float(np.percentile(rms, 95))
        if peak < 1e-4:
            return []
        if noise_floor >= peak * 0.5:
            raw_spans.append((0, total_samples))
        else:
            threshold = min(peak * 0.35, max(noise_floor * 2.0, peak * 0.06, 0.003))
            active = rms >= threshold
            in_seg = False
            seg_s = 0
            min_sil_frames = max(1, int(0.45 / 0.05))
            sil_run = 0
            for idx, is_act in enumerate(active):
                if is_act:
                    if not in_seg:
                        seg_s = idx
                        in_seg = True
                    sil_run = 0
                elif in_seg:
                    sil_run += 1
                    if sil_run >= min_sil_frames:
                        seg_e = idx - sil_run + 1
                        s_smp = max(0, seg_s * frame_len - pad_samples)
                        e_smp = min(total_samples, seg_e * frame_len + pad_samples)
                        if e_smp > s_smp:
                            raw_spans.append((s_smp, e_smp))
                        in_seg = False
                        sil_run = 0
            if in_seg:
                s_smp = max(0, seg_s * frame_len - pad_samples)
                e_smp = min(total_samples, n_frames * frame_len + pad_samples)
                if e_smp > s_smp:
                    raw_spans.append((s_smp, e_smp))
    return raw_spans


def segment_wav_spans_for_qwen3(
    wav_path: Path,
    *,
    sample_rate: int = 16000,
    max_chunk_sec: float = 30.0,
    max_gap_merge_sec: float = 1.5,
    pad_sec: float = 0.50,
    vad_threshold: float = 0.20,
    vad_neg_threshold: float = 0.12,
    min_silence_duration_ms: int = 550,
    use_silero_vad: bool = True,
    block_sec: float = 300.0,
) -> List[Tuple[float, float]]:
    """按 5 分钟窗口流式执行 Silero VAD 并仅返回 (start_sec, end_sec) 区间列表.

    相比一次性把 2~4 小时 WAV 读成 float32（峰值 ~1.6GB 易触发 Windows 虚拟内存 MemoryError），
    流式分块每块仅占用 ~20MB 内存，彻底杜绝超长录播预取阶段的内存峰值飙升。
    """
    import numpy as np

    eff_max_sec = max(8.0, min(240.0, float(max_chunk_sec)))
    block_frames = max(sample_rate * 30, int(float(block_sec) * sample_rate))
    raw_spans: List[Tuple[int, int]] = []

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getframerate() != sample_rate or wf.getsampwidth() != 2:
            raise RuntimeError(
                f"WAV 格式不符合 {sample_rate}Hz/mono/16bit: ch={wf.getnchannels()} sr={wf.getframerate()} sw={wf.getsampwidth()}"
            )
        total_samples = wf.getnframes()
        if total_samples <= 0:
            return []

        offset = 0
        # 按整文件粒度串行持有 Silero VAD 锁，避免多路预取线程按 5 分钟块轮转交错导致首批 3 场同时拖延 ~3 倍才喂给 GPU
        vad_ctx = _VAD_LOCK if use_silero_vad else contextlib.nullcontext()
        with vad_ctx:
            while offset < total_samples:
                read_n = min(block_frames, total_samples - offset)
                raw_bytes = wf.readframes(read_n)
                if not raw_bytes:
                    break
                block_arr = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32)
                del raw_bytes
                block_arr *= np.float32(1.0 / 32768.0)
                actual_n = int(len(block_arr))
                local_spans = _detect_speech_spans_in_block(
                    block_arr,
                    sample_rate=sample_rate,
                    max_chunk_sec=eff_max_sec,
                    pad_sec=pad_sec,
                    vad_threshold=vad_threshold,
                    vad_neg_threshold=vad_neg_threshold,
                    min_silence_duration_ms=min_silence_duration_ms,
                    use_silero_vad=use_silero_vad,
                )
                for ls, le in local_spans:
                    raw_spans.append((offset + ls, min(total_samples, offset + le)))
                del block_arr
                offset += actual_n

        if not raw_spans:
            return []

        max_samples = int(eff_max_sec * sample_rate)
        max_gap_samples = int(max_gap_merge_sec * sample_rate)
        merged: List[Tuple[int, int]] = []
        for s, e in raw_spans:
            if not merged:
                merged.append((s, e))
                continue
            ps, pe = merged[-1]
            if (s - pe) <= max_gap_samples and (e - ps) <= max_samples:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))

        min_samples = int(0.18 * sample_rate)
        final_spans: List[Tuple[float, float]] = []
        for s, e in merged:
            if (e - s) <= max_samples:
                sub_spans = [(s, e)]
            else:
                wf.setpos(s)
                seg_raw = wf.readframes(e - s)
                seg_arr = np.frombuffer(seg_raw, dtype="<i2").astype(np.float32)
                del seg_raw
                seg_arr *= np.float32(1.0 / 32768.0)
                sub_spans = [
                    (s + cs, s + ce)
                    for cs, ce in _split_span_by_energy_valley(
                        seg_arr, 0, len(seg_arr), sample_rate, eff_max_sec
                    )
                ]
                del seg_arr
            for cs, ce in sub_spans:
                if (ce - cs) < min_samples and len(merged) > 1:
                    continue
                final_spans.append((cs / sample_rate, ce / sample_rate))

    gc.collect()
    return final_spans


def _read_wav_span_chunks_as_float32(
    wav_path: Path,
    spans: Sequence[Tuple[float, float]],
    *,
    sample_rate: int = 16000,
) -> List[Tuple[float, float, Any]]:
    """按给定 (start_sec, end_sec) 区间流式读取当前批次的 float32 语音块，避免整场常驻内存."""
    import numpy as np

    out: List[Tuple[float, float, Any]] = []
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getframerate() != sample_rate or wf.getsampwidth() != 2:
            raise RuntimeError(
                f"WAV 格式不符合 {sample_rate}Hz/mono/16bit: ch={wf.getnchannels()} sr={wf.getframerate()} sw={wf.getsampwidth()}"
            )
        total_frames = wf.getnframes()
        for cs, ce in spans:
            s0 = max(0, min(total_frames, int(round(float(cs) * sample_rate))))
            e0 = max(s0, min(total_frames, int(round(float(ce) * sample_rate))))
            n_frames = e0 - s0
            if n_frames <= 0:
                continue
            wf.setpos(s0)
            raw = wf.readframes(n_frames)
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            out.append((float(cs), float(ce), arr))
    return out


def _encode_vllm_transcribe_payload_from_wav(
    wav_path: Path,
    spans: Sequence[Tuple[float, float]],
    *,
    sample_rate: int = 16000,
    context: str = "",
    language: Optional[str] = "Chinese",
    return_time_stamps: bool = True,
    max_new_tokens: int = 512,
) -> Tuple[bytes, List[Tuple[float, float]]]:
    """直接从 16kHz int16 WAV 流式打包当前批次二进制帧（零 float32 分配、零整片驻留 Windows 内存）."""
    pcm_parts: List[bytes] = []
    lengths: List[int] = []
    durations: List[float] = []
    valid_spans: List[Tuple[float, float]] = []

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getframerate() != sample_rate or wf.getsampwidth() != 2:
            raise RuntimeError(
                f"WAV 格式不符合 {sample_rate}Hz/mono/16bit: ch={wf.getnchannels()} sr={wf.getframerate()} sw={wf.getsampwidth()}"
            )
        total_frames = wf.getnframes()
        for cs, ce in spans:
            s0 = max(0, min(total_frames, int(round(float(cs) * sample_rate))))
            e0 = max(s0, min(total_frames, int(round(float(ce) * sample_rate))))
            n_frames = e0 - s0
            if n_frames <= 0:
                continue
            wf.setpos(s0)
            raw = wf.readframes(n_frames)
            actual_samples = len(raw) // 2
            if actual_samples <= 0:
                continue
            pcm_parts.append(raw[: actual_samples * 2])
            lengths.append(actual_samples)
            durations.append(round(max(0.1, float(ce - cs)), 3))
            valid_spans.append((float(cs), float(ce)))

    header = json.dumps(
        {
            "sample_rate": int(sample_rate),
            "dtype": "int16",
            "context": str(context or ""),
            "language": language,
            "return_time_stamps": bool(return_time_stamps),
            "max_new_tokens": int(max_new_tokens),
            "chunk_lengths": lengths,
            "chunk_durations": durations,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    return struct.pack("<I", len(header)) + header + b"".join(pcm_parts), valid_spans


DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "huggingface"
DEFAULT_ASR_TMP_DIR = PROJECT_ROOT / "data" / "tmp_asr"


def _silence_third_party_asr_loggers() -> None:
    """屏蔽 httpx / transformers / qwen_asr 的冗余 INFO/进度条日志，只保留预取/推理进度与报错."""
    for name, level in (
        ("httpx", logging.WARNING),
        ("httpcore", logging.WARNING),
        ("urllib3", logging.WARNING),
        ("huggingface_hub", logging.ERROR),
        ("transformers", logging.ERROR),
        ("transformers.generation.utils", logging.ERROR),
        ("transformers.generation.configuration_utils", logging.ERROR),
        ("qwen_asr", logging.WARNING),
    ):
        logging.getLogger(name).setLevel(level)
    try:
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:
        pass


def configure_local_cache_dirs() -> Path:
    """强制将 HuggingFace / ModelScope 模型缓存与临时目录固定到项目 data/ 所在盘（如 E 盘），绝不占用 C 盘."""
    DEFAULT_HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_ASR_TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_CACHE_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(DEFAULT_HF_CACHE_DIR / "hub"))
    os.environ.setdefault("MODELSCOPE_CACHE", str(PROJECT_ROOT / "data" / "cache" / "modelscope"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    # 防止动态分桶切换张量形状时 PyTorch CUDA 显存池碎片膨胀触发 Windows WDDM 共享内存换页
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:128,garbage_collection_threshold:0.8",
    )
    return DEFAULT_ASR_TMP_DIR


def _resolve_local_hf_snapshot(repo_id: str) -> Optional[Path]:
    """若 HuggingFace 模型已完整缓存在本地目录，直接返回本地快照路径，彻底跳过联网检查."""
    raw = str(repo_id or "").strip()
    if not raw:
        return None
    direct = Path(raw)
    if direct.is_dir() and (direct / "config.json").is_file():
        return direct

    if "/" not in raw:
        return None
    cache_folder_name = "models--" + raw.replace("/", "--")

    hub_roots: List[Path] = []
    for env_key in ("HUGGINGFACE_HUB_CACHE",):
        v = os.environ.get(env_key, "").strip()
        if v:
            hub_roots.append(Path(v))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        hub_roots.append(Path(hf_home) / "hub")
    hub_roots.append(DEFAULT_HF_CACHE_DIR / "hub")

    def _is_valid_snapshot(snap: Path) -> bool:
        if not snap.is_dir() or not (snap / "config.json").is_file():
            return False
        has_weights = (
            any(snap.glob("*.safetensors"))
            or any(snap.glob("*.bin"))
            or (snap / "model.safetensors.index.json").is_file()
        )
        return has_weights

    seen: set[str] = set()
    for hub in hub_roots:
        key = str(hub.resolve()) if hub.exists() else str(hub)
        if key in seen or not hub.is_dir():
            continue
        seen.add(key)
        repo_dir = hub / cache_folder_name
        if not repo_dir.is_dir():
            continue
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
            if rev:
                cand = repo_dir / "snapshots" / rev
                if _is_valid_snapshot(cand):
                    return cand
        snaps_dir = repo_dir / "snapshots"
        if snaps_dir.is_dir():
            cands = sorted(
                (p for p in snaps_dir.iterdir() if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for cand in cands:
                if _is_valid_snapshot(cand):
                    return cand
    return None


class BaseAsrEngine(ABC):
    """本地 GPU ASR 引擎统一抽象基类."""

    engine_name: str
    model_name: str
    device: str
    compute_type: str
    subtitle_lan: str
    subtitle_source: str

    def build_prompt(
        self,
        up_name: str = "",
        title: str = "",
        *,
        pub_date: str = "",
        scene_type: str = "",
    ) -> str:
        return f"{DEFAULT_ZHIJIANG_PROMPT} 当前场次主播：{up_name}，标题：{title[:40]}。"

    @abstractmethod
    def transcribe_file(
        self,
        audio_path: Path,
        *,
        initial_prompt: str = DEFAULT_ZHIJIANG_PROMPT,
        language: str = "zh",
        up_name: Optional[str] = None,
        pub_date: Optional[str] = None,
    ) -> Tuple[List[CleanedSubtitleItem], float]:
        """转录音频文件并返回清洗（含繁转简与专有名词纠错）后的句级字幕列表与实际推理耗时（秒）."""


class LocalWhisperEngine(BaseAsrEngine):
    """封装 faster-whisper GPU 推理，支持 BatchedInferencePipeline 批量加速."""

    engine_name = "whisper"
    subtitle_source = "asr_whisper"

    def __init__(
        self,
        model_name: str = DEFAULT_WHISPER_MODEL,
        *,
        device: str = "auto",
        compute_type: str = "int8_float16",
        batch_size: int = 12,
        beam_size: int = 2,
        word_timestamps: bool = True,
        chunk_length: int = 10,
        use_hf_mirror: bool = False,
    ):
        configure_local_cache_dirs()
        if use_hf_mirror and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

        register_windows_cuda_dlls()

        try:
            import ctranslate2
            from faster_whisper import BatchedInferencePipeline, WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "尚未安装 faster-whisper，请执行: pip install -r requirements-asr.txt"
            ) from exc

        resolved_device = device
        resolved_compute = "int8_float16" if compute_type in ("auto", "") else compute_type
        if device == "auto":
            if ctranslate2.get_cuda_device_count() > 0:
                resolved_device = "cuda"
            else:
                resolved_device = "cpu"
                if resolved_compute in ("float16", "int8_float16", "bfloat16"):
                    resolved_compute = "int8"

        self.model_name = resolve_model_name("whisper", model_name)
        self.device = resolved_device
        self.compute_type = resolved_compute
        self.batch_size = max(1, int(batch_size))
        self.beam_size = max(1, int(beam_size))
        self.word_timestamps = bool(word_timestamps)
        self.chunk_length = max(5, min(30, int(chunk_length)))
        self.subtitle_lan = resolve_asr_subtitle_lan(
            "whisper", self.model_name, word_timestamps=self.word_timestamps
        )

        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )
        self._batched = (
            BatchedInferencePipeline(model=self._model)
            if self.batch_size > 1
            else None
        )

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        initial_prompt: str = DEFAULT_ZHIJIANG_PROMPT,
        language: str = "zh",
        up_name: Optional[str] = None,
        pub_date: Optional[str] = None,
    ) -> Tuple[List[CleanedSubtitleItem], float]:
        """转录音频文件并返回清洗（含繁转简）后的句级字幕列表与实际推理耗时（秒）."""
        t0 = time.perf_counter()
        vad_params = {
            "min_silence_duration_ms": 250,
            "speech_pad_ms": 120,
            "max_speech_duration_s": 8,
        }
        audio_input = (
            load_16k_wav_as_float32(audio_path)
            if audio_path.suffix.lower() == ".wav"
            else str(audio_path)
        )

        common_kwargs: Dict[str, Any] = {
            "language": language,
            "vad_filter": True,
            "vad_parameters": vad_params,
            "initial_prompt": initial_prompt,
            "condition_on_previous_text": False,
            "word_timestamps": self.word_timestamps,
            "beam_size": self.beam_size,
            "repetition_penalty": 1.1,
            "no_repeat_ngram_size": 3,
            "compression_ratio_threshold": 2.2,
            "no_speech_threshold": 0.6,
        }
        if self._batched is not None:
            segments_iter, _info = self._batched.transcribe(
                audio_input,
                batch_size=self.batch_size,
                chunk_length=self.chunk_length,
                **common_kwargs,
            )
        else:
            segments_iter, _info = self._model.transcribe(
                audio_input,
                **common_kwargs,
            )

        items: List[CleanedSubtitleItem] = []
        seen: set[Tuple[float, float, str]] = set()
        for seg in segments_iter:
            for raw_start, raw_end, raw_text in _split_segment_into_lines(seg):
                text = clean_subtitle_text(raw_text, up_name=up_name, pub_date=pub_date)
                if is_noise_line(text, drop_music_tags=True) or _is_whisper_hallucination(text):
                    continue
                start_sec, end_sec = normalize_timestamp(raw_start, raw_end)
                key = (start_sec, end_sec, text)
                if key in seen:
                    continue
                seen.add(key)
                items.append(
                    CleanedSubtitleItem(start_sec=start_sec, end_sec=end_sec, content=text)
                )

        items.sort(key=lambda x: (x.start_sec, x.end_sec))
        del audio_input
        gc.collect()
        elapsed = round(time.perf_counter() - t0, 2)
        return items, elapsed


def _estimate_qwen3_max_new_tokens(max_chunk_dur_sec: float, *, ceiling: int = 512) -> int:
    """按当前 batch 最长音频时长动态计算 max_new_tokens，防止单条静音/BGM 幻觉拖死整批跑满 512 步."""
    cap = max(64, int(ceiling))
    dur = max(0.0, float(max_chunk_dur_sec))
    # 中文高速口语约 6~8 token/s，按 9 token/s + 40 冗余留足余量，30s 块约 310 tokens
    est = int(dur * 9.0) + 40
    return min(cap, max(64, est))


def _build_qwen3_dynamic_batches(
    chunks: Sequence[Tuple[float, float, Any]],
    *,
    max_batch_items: int,
    max_padded_audio_sec: float,
    max_len_ratio: float = 2.0,
) -> List[List[Tuple[float, float, Any]]]:
    """按音频时长降序分桶并按 padded 音频总时长预算动态组批.

    优势：
      1. 降序优先跑最长 batch，一次性预热 PyTorch CUDA 显存缓存池，减少碎片化；
      2. 同批音频时长高度接近，消除短句陪跑 30s 长句的 padding 与自回归解码浪费；
      3. 严格限制 batch_len * max_dur <= max_padded_audio_sec，30s 长块自动缩 batch 防 12GB 显存溢出换页，
         短块（2~8s）自动放大 batch 吃满 GPU 算力。
    """
    if not chunks:
        return []
    eff_max_items = max(1, int(max_batch_items))
    eff_budget = max(10.0, float(max_padded_audio_sec))
    eff_ratio = max(1.1, float(max_len_ratio))

    sorted_chunks = sorted(
        chunks,
        key=lambda c: (-(c[1] - c[0]), c[0]),
    )

    batches: List[List[Tuple[float, float, Any]]] = []
    cur: List[Tuple[float, float, Any]] = []
    cur_max_dur = 0.0

    for item in sorted_chunks:
        dur = max(0.1, float(item[1] - item[0]))
        if not cur:
            cur = [item]
            cur_max_dur = dur
            continue

        next_len = len(cur) + 1
        # 由于降序排列，cur_max_dur >= dur，整批 pad 后的显存开销与 cur_max_dur * next_len 成正比
        within_items = next_len <= eff_max_items
        within_budget = (cur_max_dur * next_len) <= eff_budget
        within_ratio = (cur_max_dur / max(0.25, dur)) <= eff_ratio

        if within_items and within_budget and within_ratio:
            cur.append(item)
        else:
            batches.append(cur)
            cur = [item]
            cur_max_dur = dur

    if cur:
        batches.append(cur)
    return batches


def _resolve_qwen3_batch_budget(
    *,
    model_name: str,
    base_batch_size: int,
    vram_gb: Optional[float],
    device: str,
) -> Tuple[int, float]:
    """根据显卡物理显存与模型规格计算 (动态最大 batch 条数, 单批 padded 音频时长安全预算秒数)."""
    base = max(1, int(base_batch_size))
    if base == 1:
        return 1, 240.0

    is_small_model = "0.6b" in str(model_name or "").lower()
    if device != "cuda" or vram_gb is None or vram_gb <= 0:
        max_items = max(base, min(12, base * 3))
        budget = max(96.0, base * 30.0)
        return max_items, budget

    if vram_gb <= 9.0:
        max_items, budget = 6, 56.0
    elif vram_gb <= 13.5:
        # 12GB 显卡（如 RTX 5070 Ti Laptop 11.9GB）：加载模型后已主动 empty_cache() 释放 ~4GB 临时池，
        # 权重常驻 ~5.9GB；配合 82% 水位线回收，max_items=10, budget=92s 可让 30s 长块跑 batch=3、
        # 15s 块跑 batch=6、<=9s 短块跑 batch=10，吃满并发吞吐同时避开 batch=12 触发的 WDDM 换页红线。
        max_items, budget = 10, 92.0
    elif vram_gb <= 18.0:
        max_items, budget = 14, 140.0
    else:
        max_items, budget = 20, 210.0

    if is_small_model:
        max_items = min(20, max_items + 6)
        budget = round(budget * 1.5, 1)

    # 若用户显式传了极小 batch_size（如 2），不过度放大短块上限
    max_items = max(min(base, max_items), min(max_items, base * 3))
    return max_items, budget


class VllmServiceUnavailableError(RuntimeError):
    """本地 WSL2 / Linux vLLM 推理服务不可达或重试等待自愈后仍未恢复."""


def _probe_qwen3_vllm_server(url: str, timeout: float = 0.8) -> Optional[Dict[str, Any]]:
    """探测本地 WSL2 / Linux Qwen3 vLLM 推理服务健康状态."""
    base = str(url or "").strip().rstrip("/")
    if not base:
        return None
    req = urllib.request.Request(
        f"{base}/health",
        headers={"Connection": "close"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict) and data.get("ok"):
                return data
            return None
    except Exception:
        return None


def _encode_vllm_transcribe_payload(
    batch: Sequence[Tuple[float, float, Any]],
    *,
    sample_rate: int = 16000,
    context: str = "",
    language: Optional[str] = "Chinese",
    return_time_stamps: bool = True,
    max_new_tokens: int = 512,
) -> bytes:
    """将语音块打包为紧凑二进制帧: [4B header_len][JSON header][int16 PCM]."""
    import numpy as np

    pcm_parts: List[bytes] = []
    lengths: List[int] = []
    durations: List[float] = []
    for cs, ce, c_aud in batch:
        arr = np.asarray(c_aud, dtype=np.float32).reshape(-1)
        pcm_i16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
        pcm_parts.append(pcm_i16.tobytes())
        lengths.append(int(pcm_i16.shape[0]))
        durations.append(round(max(0.1, float(ce - cs)), 3))

    header = json.dumps(
        {
            "sample_rate": int(sample_rate),
            "dtype": "int16",
            "context": str(context or ""),
            "language": language,
            "return_time_stamps": bool(return_time_stamps),
            "max_new_tokens": int(max_new_tokens),
            "chunk_lengths": lengths,
            "chunk_durations": durations,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    return struct.pack("<I", len(header)) + header + b"".join(pcm_parts)


def _post_vllm_transcribe_chunks(
    url: str,
    payload: bytes,
    *,
    timeout: float = 600.0,
    max_retries: int = 4,
    recovery_wait_sec: float = 120.0,
    progress_cb: Optional[ProgressCallback] = None,
    on_health_change: Optional[Callable[[bool], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """调用本地 WSL2 / Linux vLLM 服务执行整批语音块 ASR + ForcedAligner（内置自愈等待、日志可见与预取联动暂停）."""
    base = str(url or "").strip().rstrip("/")
    last_err: Optional[Exception] = None
    last_was_conn_or_503 = False
    eff_retries = max(1, int(max_retries))
    marked_unhealthy = False

    try:
        for attempt in range(1, eff_retries + 1):
            if stop_event is not None and stop_event.is_set():
                raise VllmServiceUnavailableError("任务已收到停止信号，取消 vLLM 请求")
            req = urllib.request.Request(
                f"{base}/transcribe_chunks",
                data=payload,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Connection": "close",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                if marked_unhealthy:
                    if on_health_change is not None:
                        on_health_change(True)
                    marked_unhealthy = False
                return result
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                last_err = RuntimeError(f"vLLM 服务返回 HTTP {exc.code}: {detail}")
                retryable = exc.code in (500, 502, 503, 504)
                low_det = detail.lower()
                last_was_conn_or_503 = exc.code in (502, 503, 504) or (
                    exc.code == 500
                    and any(k in low_det for k in ("out of memory", "enginedeaderror", "cuda error"))
                )
            except Exception as exc:
                last_err = RuntimeError(f"调用 vLLM 服务失败 ({base}): {exc}")
                retryable = True
                last_was_conn_or_503 = True

            if (not retryable) or attempt >= eff_retries:
                break

            if not marked_unhealthy:
                marked_unhealthy = True
                if on_health_change is not None:
                    on_health_change(False)

            short_reason = str(last_err)[:140]
            if progress_cb is not None:
                progress_cb(
                    f"[vLLM 自愈重试 {attempt}/{eff_retries}] 推理服务异常（{short_reason}），"
                    f"已暂停预取并等待服务恢复（最长 {recovery_wait_sec:.0f}s）..."
                )

            wait_start = time.monotonic()
            wait_deadline = wait_start + max(1.0, float(recovery_wait_sec))
            last_hb = wait_start
            recovered = False
            while time.monotonic() < wait_deadline:
                if stop_event is not None and stop_event.is_set():
                    raise VllmServiceUnavailableError("任务已收到停止信号，中止等待 vLLM 自愈")
                time.sleep(min(2.0, max(0.05, wait_deadline - time.monotonic())))
                if _probe_qwen3_vllm_server(base, timeout=1.5) is not None:
                    recovered = True
                    break
                now_m = time.monotonic()
                if progress_cb is not None and (now_m - last_hb) >= 20.0:
                    waited = now_m - wait_start
                    progress_cb(
                        f"[vLLM 自愈等待] 已等待 {waited:.0f}s/{recovery_wait_sec:.0f}s，"
                        f"继续探测 {base}/health ..."
                    )
                    last_hb = now_m

            if recovered:
                if progress_cb is not None:
                    progress_cb(
                        f"[vLLM 自愈恢复] 推理服务 ({base}) 已重新就绪，继续重试当前批次..."
                    )
                if on_health_change is not None:
                    on_health_change(True)
                marked_unhealthy = False
    finally:
        if marked_unhealthy and on_health_change is not None:
            on_health_change(True)

    assert last_err is not None
    if last_was_conn_or_503:
        raise VllmServiceUnavailableError(str(last_err)) from last_err
    raise last_err


def _normalize_vllm_http_timestamps(raw_ts: Any) -> Any:
    """将 vLLM HTTP 返回的 [[text, start, end], ...] 还原为标准 dict 列表."""
    if not isinstance(raw_ts, list):
        return raw_ts
    out: List[Dict[str, Any]] = []
    for it in raw_ts:
        if isinstance(it, (list, tuple)) and len(it) >= 3:
            out.append({"text": str(it[0]), "start_time": float(it[1]), "end_time": float(it[2])})
        elif isinstance(it, dict):
            out.append(it)
    return out


class LocalQwen3AsrEngine(BaseAsrEngine):
    """封装 Qwen3-ASR（1.7B / 0.6B）+ Qwen3-ForcedAligner-0.6B 长音频动态分桶 / vLLM 推理."""

    engine_name = "qwen3"
    subtitle_source = "asr_qwen3"

    def __init__(
        self,
        model_name: str = DEFAULT_QWEN3_MODEL,
        *,
        aligner_model_name: Optional[str] = DEFAULT_QWEN3_ALIGNER,
        device: str = "auto",
        compute_type: str = "auto",
        batch_size: int = 4,
        word_timestamps: bool = True,
        chunk_length: int = 30,
        max_new_tokens: int = 512,
        use_hf_mirror: bool = False,
        qwen_backend: str = "auto",
        vllm_url: Optional[str] = None,
        gpu_memory_utilization: Optional[float] = None,
        _model_instance: Any = None,
    ):
        configure_local_cache_dirs()
        if use_hf_mirror and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

        register_windows_cuda_dlls()

        self.model_name = resolve_model_name("qwen3", model_name)
        self.batch_size = max(1, int(batch_size))
        self.chunk_length = max(10, min(240, int(chunk_length)))
        self.max_new_tokens = max(128, int(max_new_tokens))
        self.word_timestamps = bool(word_timestamps)
        eff_aligner = (aligner_model_name or "").strip()
        self.aligner_model_name = (
            eff_aligner
            if (self.word_timestamps and eff_aligner and eff_aligner.lower() != "none")
            else None
        )
        self.subtitle_lan = resolve_asr_subtitle_lan(
            "qwen3", self.model_name, word_timestamps=self.word_timestamps
        )
        self._torch: Any = None
        self._local_aligner: Any = None
        self.vram_gb: Optional[float] = None
        self.backend: str = "transformers"
        self.vllm_url: Optional[str] = None
        self.vllm_server_has_aligner: bool = False
        self.vllm_macro_batch_size: int = 64
        self.gpu_memory_utilization: Optional[float] = gpu_memory_utilization
        self.max_dynamic_batch_size, self.padded_audio_budget_sec = _resolve_qwen3_batch_budget(
            model_name=self.model_name,
            base_batch_size=self.batch_size,
            vram_gb=None,
            device="cpu" if device == "cpu" else "auto",
        )

        if _model_instance is not None:
            # 测试注入桩模式：跳过真实模型加载
            self.device = "cuda" if device == "auto" else device
            self.compute_type = "bfloat16" if compute_type in ("auto", "") else compute_type
            self._model = _model_instance
            self.backend = "vllm" if str(qwen_backend).strip().lower() == "vllm" else "transformers"
            return

        req_backend = str(qwen_backend or "auto").strip().lower()
        if req_backend not in SUPPORTED_QWEN3_BACKENDS:
            raise ValueError(
                f"不支持的 qwen_backend: {qwen_backend}（可选: {', '.join(SUPPORTED_QWEN3_BACKENDS)}）"
            )
        explicit_url = str(vllm_url or "").strip()
        env_url = os.environ.get("ZHIJIANG_QWEN3_VLLM_URL", "").strip()
        if explicit_url and req_backend == "auto":
            req_backend = "vllm-http"

        # 1) 优先处理 vllm-http 或 auto 自动发现本地 WSL2 vLLM 推理服务
        if req_backend in ("vllm-http", "auto") and device != "cpu":
            candidate_url = explicit_url or env_url
            if not candidate_url and req_backend == "vllm-http":
                candidate_url = DEFAULT_QWEN3_VLLM_URL
            elif not candidate_url and req_backend == "auto" and not os.environ.get("PYTEST_CURRENT_TEST"):
                candidate_url = DEFAULT_QWEN3_VLLM_URL

            if candidate_url:
                health = _probe_qwen3_vllm_server(candidate_url, timeout=0.8)
                if health is not None:
                    srv_model = resolve_model_name("qwen3", health.get("model_name"))
                    srv_ts = bool(health.get("word_timestamps"))
                    model_ok = (srv_model == self.model_name)
                    if model_ok:
                        self.backend = "vllm-http"
                        self.vllm_url = candidate_url.rstrip("/")
                        self.vllm_server_has_aligner = srv_ts
                        self.device = "cuda"
                        self.compute_type = "vllm-bf16"
                        srv_vram = health.get("vram_gb")
                        if srv_vram is not None:
                            try:
                                self.vram_gb = float(srv_vram)
                            except (TypeError, ValueError):
                                pass
                        srv_max_batch = int(health.get("max_inference_batch_size") or 128)
                        # 服务端自带对齐（含 sleep_relay 显存接力）时用 128 块宏批，兼顾 ~200x 吞吐与 12GB 显存长跑稳定性
                        self.vllm_macro_batch_size = max(8, min(128 if srv_ts else 64, srv_max_batch))
                        self.max_dynamic_batch_size = srv_max_batch
                        self.padded_audio_budget_sec = float(self.vllm_macro_batch_size * self.chunk_length)
                        self._model = None
                        # 混合模式：若 WSL2 vLLM 仅运行纯 ASR（--aligner none），则在 Windows 侧本地加载轻量 ForcedAligner-0.6B
                        if self.aligner_model_name and not srv_ts:
                            import torch
                            from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner

                            self._torch = torch
                            _silence_third_party_asr_loggers()
                            _patch_qwen3_audio_encoder_attention_mask()
                            al_local = _resolve_local_hf_snapshot(self.aligner_model_name)
                            al_source = str(al_local) if al_local is not None else self.aligner_model_name
                            al_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
                            al_dtype = (
                                torch.bfloat16
                                if (al_dev.startswith("cuda") and getattr(torch.cuda, "is_bf16_supported", lambda: False)())
                                else (torch.float16 if al_dev.startswith("cuda") else torch.float32)
                            )
                            al_kwargs: Dict[str, Any] = {
                                "dtype": al_dtype,
                                "low_cpu_mem_usage": False,
                            }
                            if al_dev.startswith("cuda"):
                                al_kwargs["attn_implementation"] = (
                                    "flash_attention_2"
                                    if importlib.util.find_spec("flash_attn") is not None
                                    else "sdpa"
                                )
                            if al_local is not None:
                                al_kwargs["local_files_only"] = True
                            try:
                                self._local_aligner = Qwen3ForcedAligner.from_pretrained(al_source, **al_kwargs)
                            except Exception:
                                al_kwargs.pop("attn_implementation", None)
                                self._local_aligner = Qwen3ForcedAligner.from_pretrained(al_source, **al_kwargs)
                            if al_dev.startswith("cuda"):
                                self._local_aligner.model = self._local_aligner.model.to(al_dev)
                                self._local_aligner.device = torch.device(al_dev)
                            _silence_third_party_asr_loggers()
                            gc.collect()
                            if al_dev.startswith("cuda"):
                                try:
                                    torch.cuda.empty_cache()
                                except Exception:
                                    pass
                        return
                    if req_backend == "vllm-http":
                        raise RuntimeError(
                            f"vLLM 服务 ({candidate_url}) 模型配置不匹配：服务端为 "
                            f"model={srv_model}，本地请求为 model={self.model_name}。"
                        )
                elif req_backend == "vllm-http":
                    raise RuntimeError(
                        f"无法连接本地 WSL2 vLLM 推理服务 ({candidate_url})。\n"
                        f"请先双击运行 启动WSL2_vLLM推理服务.bat（或在 WSL2 内启动 scripts/wsl_qwen3_vllm_server.py），\n"
                        f"或改用 --qwen-backend transformers 回退到 Windows 本地推理。"
                    )

        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise RuntimeError(
                "尚未安装 Qwen3-ASR 依赖（torch / qwen-asr）。\n"
                "RTX 50 系显卡（Windows CUDA 12.8）请执行：\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
                "  pip install -r requirements-asr-qwen3.txt"
            ) from exc

        self._torch = torch
        cuda_ok = bool(torch.cuda.is_available())
        if device == "auto":
            resolved_device = "cuda" if cuda_ok else "cpu"
        else:
            resolved_device = device

        if resolved_device == "cuda":
            device_map = "cuda:0"
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.set_float32_matmul_precision("high")
                self.vram_gb = round(
                    torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
                )
            except Exception:
                pass
            req_dtype = str(compute_type or "auto").strip().lower()
            if req_dtype in ("auto", "", "int8_float16", "bfloat16", "bf16"):
                bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
                torch_dtype = torch.bfloat16 if bf16_ok else torch.float16
                resolved_compute = "bfloat16" if bf16_ok else "float16"
            elif req_dtype in ("float16", "fp16"):
                torch_dtype = torch.float16
                resolved_compute = "float16"
            else:
                torch_dtype = torch.float32
                resolved_compute = "float32"
        else:
            device_map = "cpu"
            torch_dtype = torch.float32
            resolved_compute = "float32"

        self.device = resolved_device
        self.compute_type = resolved_compute
        self.max_dynamic_batch_size, self.padded_audio_budget_sec = _resolve_qwen3_batch_budget(
            model_name=self.model_name,
            base_batch_size=self.batch_size,
            vram_gb=self.vram_gb,
            device=self.device,
        )

        asr_local = _resolve_local_hf_snapshot(self.model_name)
        model_source = str(asr_local) if asr_local is not None else self.model_name

        attn_impl: Optional[str] = None
        if resolved_device == "cuda":
            attn_impl = (
                "flash_attention_2"
                if importlib.util.find_spec("flash_attn") is not None
                else "sdpa"
            )

        # 2) Linux / WSL2 进程内直连 vLLM 后端
        if req_backend == "vllm":
            if resolved_device != "cuda":
                raise RuntimeError("vLLM 后端仅支持 CUDA GPU，请确认在 Linux/WSL2 CUDA 环境下运行。")
            eff_util = gpu_memory_utilization
            if eff_util is None:
                if self.aligner_model_name:
                    eff_util = 0.62 if (self.vram_gb or 12.0) <= 13.5 else 0.72
                else:
                    eff_util = 0.80 if (self.vram_gb or 12.0) <= 13.5 else 0.85
            self.gpu_memory_utilization = float(eff_util)
            self.vllm_macro_batch_size = max(16, min(128, max(64, self.batch_size * 8)))
            self.max_dynamic_batch_size = self.vllm_macro_batch_size
            self.padded_audio_budget_sec = float(self.vllm_macro_batch_size * self.chunk_length)
            vllm_kwargs: Dict[str, Any] = {
                "model": model_source,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "max_model_len": 2048,
                "max_num_batched_tokens": 4096 if (self.vram_gb or 12.0) <= 13.5 else 8192,
                "max_num_seqs": min(64, self.vllm_macro_batch_size),
                "max_inference_batch_size": self.vllm_macro_batch_size,
                "max_new_tokens": self.max_new_tokens,
                "dtype": resolved_compute,
            }
            if self.aligner_model_name:
                _patch_qwen3_audio_encoder_attention_mask()
                aligner_local = _resolve_local_hf_snapshot(self.aligner_model_name)
                aligner_source = str(aligner_local) if aligner_local is not None else self.aligner_model_name
                aligner_kwargs_vllm: Dict[str, Any] = {
                    "dtype": torch_dtype,
                    "device_map": device_map,
                }
                if attn_impl:
                    aligner_kwargs_vllm["attn_implementation"] = attn_impl
                if aligner_local is not None:
                    aligner_kwargs_vllm["local_files_only"] = True
                vllm_kwargs["forced_aligner"] = aligner_source
                vllm_kwargs["forced_aligner_kwargs"] = aligner_kwargs_vllm
            _silence_third_party_asr_loggers()
            try:
                self._model = Qwen3ASRModel.LLM(**vllm_kwargs)
            except Exception:
                if isinstance(vllm_kwargs.get("forced_aligner_kwargs"), dict):
                    vllm_kwargs["forced_aligner_kwargs"].pop("attn_implementation", None)
                    self._model = Qwen3ASRModel.LLM(**vllm_kwargs)
                else:
                    raise
            _silence_third_party_asr_loggers()
            self.backend = "vllm"
            self.compute_type = f"vllm-{resolved_compute}"
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return

        load_kwargs: Dict[str, Any] = {
            "dtype": torch_dtype,
            "device_map": device_map,
            "max_inference_batch_size": self.max_dynamic_batch_size,
            "max_new_tokens": self.max_new_tokens,
        }
        if attn_impl:
            load_kwargs["attn_implementation"] = attn_impl
        if asr_local is not None:
            load_kwargs["local_files_only"] = True

        if self.aligner_model_name:
            aligner_local = _resolve_local_hf_snapshot(self.aligner_model_name)
            aligner_source = str(aligner_local) if aligner_local is not None else self.aligner_model_name
            load_kwargs["forced_aligner"] = aligner_source
            aligner_kwargs: Dict[str, Any] = {
                "dtype": torch_dtype,
                "device_map": device_map,
            }
            if attn_impl:
                aligner_kwargs["attn_implementation"] = attn_impl
            if aligner_local is not None:
                aligner_kwargs["local_files_only"] = True
            load_kwargs["forced_aligner_kwargs"] = aligner_kwargs

        _silence_third_party_asr_loggers()
        # 在加载 ASR 与 ForcedAligner 之前修补 qwen-asr 0.0.6 非 FA2 后端的音频窗口注意力掩码 Bug
        _patch_qwen3_audio_encoder_attention_mask()
        try:
            self._model = Qwen3ASRModel.from_pretrained(model_source, **load_kwargs)
        except Exception:
            # 若个别版本不支持显式 attn_implementation，安全回退默认加载
            load_kwargs.pop("attn_implementation", None)
            if isinstance(load_kwargs.get("forced_aligner_kwargs"), dict):
                load_kwargs["forced_aligner_kwargs"].pop("attn_implementation", None)
            self._model = Qwen3ASRModel.from_pretrained(model_source, **load_kwargs)
        _silence_third_party_asr_loggers()
        # 补齐 model 与 thinker 的 pad_token_id（优先沿用真正的 <|endoftext|>，避免每次 generate() 告警）
        try:
            outer_model = getattr(self._model, "model", None)
            outer_cfg = getattr(outer_model, "generation_config", None)
            thinker_cfg = getattr(getattr(outer_model, "thinker", None), "generation_config", None)
            preferred_pad = getattr(outer_cfg, "pad_token_id", None)
            if preferred_pad is None:
                eos_id = getattr(outer_cfg, "eos_token_id", None)
                if isinstance(eos_id, (list, tuple)) and eos_id:
                    preferred_pad = eos_id[0]
                else:
                    preferred_pad = eos_id
            if preferred_pad is not None:
                for gen_cfg in (outer_cfg, thinker_cfg):
                    if gen_cfg is not None and getattr(gen_cfg, "pad_token_id", None) is None:
                        gen_cfg.pad_token_id = preferred_pad
        except Exception:
            pass
        # 归还 from_pretrained() 加载分片权重期间残留的 ~4GB 临时 CUDA 缓存池，防止一启动就顶到 10GB 显存红线
        gc.collect()
        if resolved_device == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def build_prompt(
        self,
        up_name: str = "",
        title: str = "",
        *,
        pub_date: str = "",
        scene_type: str = "",
    ) -> str:
        # 按当前主播、联动标题、场次类型与日期动态裁剪简洁领域专有名词，
        # 既避免把「当前主播：/标题：...」整句模板塞入 system context 引发复读，
        # 又减少不相关成员粉丝名与过期旧词造成的串词/尾词幻觉。
        return build_qwen3_member_context(
            up_name=up_name,
            title=title,
            pub_date=pub_date,
            scene_type=scene_type,
        )

    @staticmethod
    def pick_language(
        title: str = "",
        part_title: str = "",
        default_language: Optional[str] = "zh",
    ) -> Optional[str]:
        return pick_qwen3_language_for_title(
            title=title,
            part_title=part_title,
            default_language=default_language,
        )

    @staticmethod
    def _resolve_language(language: Optional[str]) -> Optional[str]:
        if language is None:
            return None
        key = str(language).strip().lower()
        if key in _QWEN3_LANGUAGE_MAP:
            return _QWEN3_LANGUAGE_MAP[key]
        return str(language).strip() or None

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        initial_prompt: str = DEFAULT_ZHIJIANG_QWEN3_CONTEXT,
        language: str = "zh",
        up_name: Optional[str] = None,
        pub_date: Optional[str] = None,
        progress_cb: Optional[ProgressCallback] = None,
        progress_label: str = "",
        precomputed_chunks: Optional[List[Tuple[float, float, Any]]] = None,
        precomputed_spans: Optional[List[Tuple[float, float]]] = None,
        on_vllm_health_change: Optional[Callable[[bool], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Tuple[List[CleanedSubtitleItem], float]:
        """对长 WAV 执行智能 VAD 分段 -> 长度排序动态分桶 / 流式宏批 -> Qwen3-ASR 批量推理 -> ForcedAligner 对齐清洗."""
        t0 = time.perf_counter()
        audio: Any = None
        use_streaming_spans = False
        spans_all: List[Tuple[float, float]] = []
        chunks: List[Tuple[float, float, Any]] = []

        if precomputed_spans is not None:
            spans_all = [(float(cs), float(ce)) for cs, ce in precomputed_spans if float(ce) > float(cs)]
            if not spans_all:
                return [], round(time.perf_counter() - t0, 2)
            use_streaming_spans = True
        elif precomputed_chunks is not None:
            chunks = precomputed_chunks
            if not chunks:
                return [], round(time.perf_counter() - t0, 2)
        else:
            if self.backend == "vllm-http":
                spans_all = segment_wav_spans_for_qwen3(
                    audio_path,
                    sample_rate=16000,
                    max_chunk_sec=float(self.chunk_length),
                )
                if not spans_all:
                    return [], round(time.perf_counter() - t0, 2)
                use_streaming_spans = True
            else:
                audio = load_16k_wav_as_float32(audio_path)
                with _VAD_LOCK:
                    chunks = segment_audio_for_qwen3(
                        audio,
                        sample_rate=16000,
                        max_chunk_sec=float(self.chunk_length),
                    )
                if not chunks:
                    del audio
                    gc.collect()
                    return [], round(time.perf_counter() - t0, 2)

        qwen_lang = self._resolve_language(language)
        use_ts = bool(self.aligner_model_name)
        ctx_str = str(initial_prompt or "").strip()

        if use_streaming_spans:
            if self.backend in ("vllm-http", "vllm"):
                macro_size = max(1, int(self.vllm_macro_batch_size))
                span_batches = [
                    spans_all[i : i + macro_size] for i in range(0, len(spans_all), macro_size)
                ]
            else:
                dummy_items = [(cs, ce, None) for cs, ce in spans_all]
                span_batches = [
                    [(cs, ce) for cs, ce, _ in b]
                    for b in _build_qwen3_dynamic_batches(
                        dummy_items,
                        max_batch_items=self.max_dynamic_batch_size,
                        max_padded_audio_sec=self.padded_audio_budget_sec,
                    )
                ]
            total_chunks = len(spans_all)
            total_audio_sec = sum(max(0.0, float(ce - cs)) for cs, ce in spans_all)
            batches_iter: List[Any] = span_batches
        else:
            if self.backend in ("vllm-http", "vllm"):
                macro_size = max(1, int(self.vllm_macro_batch_size))
                batches_iter = [chunks[i : i + macro_size] for i in range(0, len(chunks), macro_size)]
            else:
                batches_iter = _build_qwen3_dynamic_batches(
                    chunks,
                    max_batch_items=self.max_dynamic_batch_size,
                    max_padded_audio_sec=self.padded_audio_budget_sec,
                )
            total_chunks = len(chunks)
            total_audio_sec = sum(max(0.0, float(ce - cs)) for cs, ce, _ in chunks)

        items: List[CleanedSubtitleItem] = []
        seen: set[Tuple[float, float, str]] = set()
        done_chunks = 0
        done_audio_sec = 0.0
        last_report_t = t0

        for raw_batch in batches_iter:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("ASR 推理收到停止信号")

            batch_spans: List[Tuple[float, float]]
            batch: List[Tuple[float, float, Any]]
            if use_streaming_spans:
                batch_spans = raw_batch
                batch_max_dur = max(max(0.1, float(ce - cs)) for cs, ce in batch_spans)
                batch = []
            else:
                batch = raw_batch
                batch_spans = [(float(cs), float(ce)) for cs, ce, _ in batch]
                batch_max_dur = max(max(0.1, float(ce - cs)) for cs, ce in batch_spans)

            batch_max_tokens = _estimate_qwen3_max_new_tokens(
                batch_max_dur, ceiling=self.max_new_tokens
            )
            results: List[Any]
            if self.backend == "vllm-http":
                ask_srv_ts = bool(use_ts and self.vllm_server_has_aligner)
                need_local_align = bool(use_ts and (not ask_srv_ts) and self._local_aligner is not None)
                if use_streaming_spans and not need_local_align:
                    payload, batch_spans = _encode_vllm_transcribe_payload_from_wav(
                        audio_path,
                        batch_spans,
                        sample_rate=16000,
                        context=ctx_str,
                        language=qwen_lang,
                        return_time_stamps=ask_srv_ts,
                        max_new_tokens=batch_max_tokens,
                    )
                    if not batch_spans:
                        continue
                else:
                    if use_streaming_spans:
                        batch = _read_wav_span_chunks_as_float32(audio_path, batch_spans, sample_rate=16000)
                        batch_spans = [(float(cs), float(ce)) for cs, ce, _ in batch]
                        if not batch:
                            continue
                    payload = _encode_vllm_transcribe_payload(
                        batch,
                        sample_rate=16000,
                        context=ctx_str,
                        language=qwen_lang,
                        return_time_stamps=ask_srv_ts,
                        max_new_tokens=batch_max_tokens,
                    )
                resp = _post_vllm_transcribe_chunks(
                    str(self.vllm_url),
                    payload,
                    progress_cb=progress_cb,
                    on_health_change=on_vllm_health_change,
                    stop_event=stop_event,
                )
                del payload
                raw_rows = resp.get("results") or []
                results = [
                    {
                        "language": str(r.get("language", "") or (qwen_lang or "Chinese")),
                        "text": str(r.get("text", "") or ""),
                        "time_stamps": _normalize_vllm_http_timestamps(r.get("time_stamps")) if ask_srv_ts else None,
                    }
                    for r in raw_rows
                ]
                if need_local_align and self._local_aligner is not None:
                    align_chunks_h: List[Tuple[float, float, Tuple[int, Any, str, str]]] = []
                    for idx_in_b, ((cs, ce, c_aud), row) in enumerate(zip(batch, results)):
                        txt = row["text"]
                        if txt.strip() and not _is_qwen3_context_echo(txt, ctx_str):
                            align_chunks_h.append((cs, ce, (idx_in_b, c_aud, txt, row["language"])))
                    if align_chunks_h:
                        al_max = 6 if (self.vram_gb or 12.0) <= 13.5 else 14
                        al_budget = 54.0 if (self.vram_gb or 12.0) <= 13.5 else 140.0
                        for al_b in _build_qwen3_dynamic_batches(
                            align_chunks_h,
                            max_batch_items=al_max,
                            max_padded_audio_sec=al_budget,
                        ):
                            a_in = [(payload_t[1], 16000) for _, _, payload_t in al_b]
                            t_in = [payload_t[2] for _, _, payload_t in al_b]
                            l_in = [payload_t[3] for _, _, payload_t in al_b]
                            if self._torch is not None:
                                with self._torch.inference_mode():
                                    al_out = self._local_aligner.align(audio=a_in, text=t_in, language=l_in)
                            else:
                                al_out = self._local_aligner.align(audio=a_in, text=t_in, language=l_in)
                            for (_, _, payload_t), al_item in zip(al_b, al_out):
                                results[payload_t[0]]["time_stamps"] = al_item
                        if self._torch is not None:
                            try:
                                self._torch.cuda.empty_cache()
                            except Exception:
                                pass
            elif self.backend == "vllm":
                if use_streaming_spans:
                    batch = _read_wav_span_chunks_as_float32(audio_path, batch_spans, sample_rate=16000)
                    batch_spans = [(float(cs), float(ce)) for cs, ce, _ in batch]
                    if not batch:
                        continue
                audio_batch = [(c_audio, 16000) for _, _, c_audio in batch]
                sp = getattr(self._model, "sampling_params", None)
                prev_max_tok = getattr(sp, "max_tokens", None) if sp is not None else None
                try:
                    if sp is not None:
                        sp.max_tokens = batch_max_tokens
                    asr_res = self._model.transcribe(
                        audio=audio_batch,
                        context=[ctx_str] * len(batch) if ctx_str else "",
                        language=[qwen_lang] * len(batch) if qwen_lang else None,
                        return_time_stamps=False,
                    )
                finally:
                    if sp is not None and prev_max_tok is not None:
                        sp.max_tokens = prev_max_tok
                if not isinstance(asr_res, (list, tuple)):
                    asr_res = [asr_res]
                results = [
                    {
                        "language": str(getattr(r, "language", "") or (qwen_lang or "Chinese")),
                        "text": str(getattr(r, "text", "") or ""),
                        "time_stamps": None,
                    }
                    for r in asr_res
                ]
                aligner = getattr(self._model, "forced_aligner", None) if use_ts else None
                if use_ts and aligner is not None:
                    align_chunks: List[Tuple[float, float, Tuple[int, Any, str, str]]] = []
                    for idx_in_b, ((cs, ce, c_aud), row) in enumerate(zip(batch, results)):
                        txt = row["text"]
                        if txt.strip() and not _is_qwen3_context_echo(txt, ctx_str):
                            align_chunks.append((cs, ce, (idx_in_b, c_aud, txt, row["language"])))
                    if align_chunks:
                        al_max = 6 if (self.vram_gb or 12.0) <= 13.5 else 14
                        al_budget = 54.0 if (self.vram_gb or 12.0) <= 13.5 else 140.0
                        for al_b in _build_qwen3_dynamic_batches(
                            align_chunks,
                            max_batch_items=al_max,
                            max_padded_audio_sec=al_budget,
                        ):
                            a_in = [(payload_t[1], 16000) for _, _, payload_t in al_b]
                            t_in = [payload_t[2] for _, _, payload_t in al_b]
                            l_in = [payload_t[3] for _, _, payload_t in al_b]
                            if self._torch is not None:
                                with self._torch.inference_mode():
                                    al_out = aligner.align(audio=a_in, text=t_in, language=l_in)
                            else:
                                al_out = aligner.align(audio=a_in, text=t_in, language=l_in)
                            for (_, _, payload_t), al_item in zip(al_b, al_out):
                                results[payload_t[0]]["time_stamps"] = al_item
            else:
                if use_streaming_spans:
                    batch = _read_wav_span_chunks_as_float32(audio_path, batch_spans, sample_rate=16000)
                    batch_spans = [(float(cs), float(ce)) for cs, ce, _ in batch]
                    if not batch:
                        continue
                audio_batch = [(c_audio, 16000) for _, _, c_audio in batch]
                call_kwargs: Dict[str, Any] = {
                    "audio": audio_batch,
                    "context": [ctx_str] * len(batch) if ctx_str else "",
                    "language": [qwen_lang] * len(batch) if qwen_lang else None,
                    "return_time_stamps": use_ts,
                }
                has_max_tokens_attr = hasattr(self._model, "max_new_tokens")
                prev_max_tokens = getattr(self._model, "max_new_tokens", None) if has_max_tokens_attr else None
                try:
                    if has_max_tokens_attr:
                        self._model.max_new_tokens = batch_max_tokens
                    if self._torch is not None:
                        with self._torch.inference_mode():
                            results = self._model.transcribe(**call_kwargs)
                    else:
                        results = self._model.transcribe(**call_kwargs)
                finally:
                    if has_max_tokens_attr:
                        self._model.max_new_tokens = prev_max_tokens
                if not isinstance(results, (list, tuple)):
                    results = list(results) if isinstance(results, tuple) else [results]

            for (c_start, c_end), res in zip(batch_spans, results):
                if isinstance(res, dict):
                    raw_text = str(res.get("text", "") or "")
                    raw_ts = res.get("time_stamps") if use_ts else None
                else:
                    raw_text = str(getattr(res, "text", "") or "")
                    raw_ts = getattr(res, "time_stamps", None) if use_ts else None
                # 断句前整块拦截 Qwen3 Context 复读幻觉，避免整段热词/标题被切碎后漏网
                if not raw_text.strip() or _is_qwen3_context_echo(raw_text, ctx_str):
                    continue
                for raw_start, raw_end, seg_text in _align_text_with_qwen_timestamps(
                    raw_text,
                    raw_ts,
                    chunk_start=c_start,
                    chunk_end=c_end,
                ):
                    text = clean_subtitle_text(seg_text, up_name=up_name, pub_date=pub_date)
                    if (
                        is_noise_line(text, drop_music_tags=True)
                        or _is_whisper_hallucination(text)
                        or _is_qwen3_context_echo(text, ctx_str)
                    ):
                        continue
                    start_sec, end_sec = normalize_timestamp(raw_start, raw_end)
                    key = (start_sec, end_sec, text)
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append(
                        CleanedSubtitleItem(start_sec=start_sec, end_sec=end_sec, content=text)
                    )

            done_chunks += len(batch_spans)
            done_audio_sec += sum(max(0.0, float(ce - cs)) for cs, ce in batch_spans)
            del results
            batch = []
            # 水位线护栏：当 CUDA 缓存池逼近物理显存 82%（12GB 卡约 9.8GB）时主动回收碎片，阻止 Windows WDDM 换页
            if self._torch is not None and self.device == "cuda" and self.vram_gb:
                try:
                    reserved_gb = self._torch.cuda.memory_reserved(0) / (1024**3)
                    if reserved_gb >= self.vram_gb * 0.82:
                        self._torch.cuda.empty_cache()
                except Exception:
                    pass
            now_t = time.perf_counter()
            if progress_cb and done_chunks < total_chunks and (now_t - last_report_t) >= 15.0:
                elapsed_so_far = max(0.01, now_t - t0)
                if total_audio_sec > 0 and done_audio_sec > 0:
                    pct = min(99.0, (done_audio_sec / total_audio_sec) * 100.0)
                    eta_sec = (elapsed_so_far / done_audio_sec) * max(0.0, total_audio_sec - done_audio_sec)
                    cur_rtf = done_audio_sec / elapsed_so_far
                    speed_tag = f" ({cur_rtf:.1f}x)"
                else:
                    pct = (done_chunks / total_chunks) * 100.0
                    eta_sec = (elapsed_so_far / max(1, done_chunks)) * (total_chunks - done_chunks)
                    speed_tag = ""
                prefix = f"{progress_label} " if progress_label else ""
                progress_cb(
                    f"[处理进度] {prefix}{done_chunks}/{total_chunks} 块 (音频 {pct:.0f}%) | "
                    f"已耗时 {elapsed_so_far:.0f}s{speed_tag} | 预计剩余 {eta_sec:.0f}s"
                )
                last_report_t = now_t

        items.sort(key=lambda x: (x.start_sec, x.end_sec))
        del batches_iter
        del chunks
        del spans_all
        del audio
        gc.collect()
        if self._torch is not None and self.device == "cuda":
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass
        elapsed = round(time.perf_counter() - t0, 2)
        return items, elapsed


def create_asr_engine(
    engine: str = "qwen3",
    *,
    model_name: Optional[str] = None,
    aligner_model_name: Optional[str] = DEFAULT_QWEN3_ALIGNER,
    device: str = "auto",
    compute_type: str = "auto",
    batch_size: Optional[int] = None,
    beam_size: int = 2,
    word_timestamps: bool = True,
    chunk_length: Optional[int] = None,
    max_new_tokens: int = 512,
    use_hf_mirror: bool = False,
    qwen_backend: str = "auto",
    vllm_url: Optional[str] = None,
    gpu_memory_utilization: Optional[float] = None,
) -> BaseAsrEngine:
    """ASR 引擎工厂：按 engine='qwen3'|'whisper'|'auto' 创建对应本地 GPU 推理实例."""
    eff_engine = normalize_asr_engine(engine)
    resolved_model = resolve_model_name(eff_engine, model_name)

    if eff_engine == "qwen3":
        eff_batch = 4 if batch_size is None else max(1, int(batch_size))
        eff_chunk = 30 if chunk_length is None else int(chunk_length)
        return LocalQwen3AsrEngine(
            model_name=resolved_model,
            aligner_model_name=aligner_model_name,
            device=device,
            compute_type=compute_type,
            batch_size=eff_batch,
            word_timestamps=word_timestamps,
            chunk_length=eff_chunk,
            max_new_tokens=max_new_tokens,
            use_hf_mirror=use_hf_mirror,
            qwen_backend=qwen_backend,
            vllm_url=vllm_url,
            gpu_memory_utilization=gpu_memory_utilization,
        )

    eff_batch = 12 if batch_size is None else max(1, int(batch_size))
    eff_chunk = 10 if chunk_length is None else int(chunk_length)
    eff_compute = "int8_float16" if compute_type in ("auto", "") else compute_type
    return LocalWhisperEngine(
        model_name=resolved_model,
        device=device,
        compute_type=eff_compute,
        batch_size=eff_batch,
        beam_size=beam_size,
        word_timestamps=word_timestamps,
        chunk_length=eff_chunk,
        use_hf_mirror=use_hf_mirror,
    )


@dataclass
class AsrBackfillSummary:
    run_id: str
    model: str
    device: str
    engine: str = "whisper"
    subtitle_lan: str = ""
    retranscribe_mode: str = "none"
    workers: int = 1
    prefetch: int = 1
    candidates: int = 0
    parts_ok: int = 0
    parts_fused: int = 0
    parts_empty: int = 0
    parts_failed: int = 0
    lines_inserted: int = 0
    total_audio_sec: int = 0
    total_asr_sec: float = 0.0
    wall_sec: float = 0.0
    errors: List[str] = field(default_factory=list)


def _is_official_subtitle_lan(lan: Optional[str]) -> bool:
    s = str(lan or "").strip().lower()
    return bool(s and not s.startswith("asr") and not s.startswith("fused-"))


def _is_fused_subtitle_lan(lan: Optional[str]) -> bool:
    s = str(lan or "").strip().lower()
    return s.startswith("fused-")


def list_asr_targets(
    db: CorpusDB,
    *,
    bvid: Optional[str] = None,
    page: Optional[int] = None,
    up_name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    days: Optional[int] = None,
    min_duration: int = 15,
    max_duration: Optional[int] = None,
    shortest_first: bool = False,
    limit: Optional[int] = 5,
    include_ok_force: bool = False,
    retranscribe_legacy_asr: bool = False,
    retranscribe_mode: str = "none",
    source_lan: Optional[str] = None,
    target_subtitle_lan: Optional[str] = None,
    include_asr_empty: bool = False,
    fuse_official: bool = False,
    target_parts: Optional[Sequence[Tuple[str, int]]] = None,
) -> List[Dict[str, Any]]:
    """查询待 ASR 补录或重推理的回放分 P 列表.

    retranscribe_mode 说明：
      - 'none'          : 默认仅补录无字幕分 P（subtitle_status='no_subtitle'）；若配合 source_lan 则按源语言筛选重录；
      - 'legacy'        : 仅重录旧版粗断句 Whisper（subtitle_lan='asr-large-v3-turbo'）；
      - 'whisper'       : 重录全部 Whisper 推理过的分 P（legacy + v2 + 其他 Whisper 模型），自动跳过已是 target_subtitle_lan 的分 P；
      - 'asr_all'       : 重录全部历史上由本地 ASR 推理过的分 P（subtitle_lan LIKE 'asr%'），绝不触碰 B 站官方 ai-zh 字幕，
                          自动跳过已是 target_subtitle_lan 的分 P（支持断点续跑）；
      - 'official_fuse' : 筛选已有 B 站官方字幕（如 ai-zh / zh-CN）且尚未融合的分 P，用 Qwen3 跑一遍并与官方字幕互补融合为 fused-qwen3-ai-zh；
      - 'all'           : 重录所有已入库分 P（含 B 站自带字幕与无字幕），同样默认跳过已是 target_subtitle_lan 的分 P；
      若传入 include_ok_force=True，则连已是 target_subtitle_lan 的分 P 也会强制重录覆盖。
    """
    eff_mode = str(retranscribe_mode or "none").strip().lower()
    if eff_mode not in VALID_RETRANSCRIBE_MODES:
        raise ValueError(
            f"不支持的 retranscribe_mode={retranscribe_mode!r}，可选值：{VALID_RETRANSCRIBE_MODES}"
        )
    if retranscribe_legacy_asr and eff_mode == "none":
        eff_mode = "legacy"
    if fuse_official and eff_mode == "none" and not (source_lan and source_lan.strip()):
        eff_mode = "official_fuse"
    if days is not None and int(days) > 0 and not date_from:
        date_from = (datetime.now() - timedelta(days=int(days))).strftime("%Y-%m-%d")

    clauses = ["1=1"]
    params: List[Any] = []
    clean_source_lan = str(source_lan or "").strip()

    if clean_source_lan:
        # 显式指定源 subtitle_lan（支持 * 或 % 通配符）
        if "*" in clean_source_lan or "%" in clean_source_lan:
            like_pat = clean_source_lan.replace("*", "%")
            clauses.append("subtitle_lan LIKE ?")
            params.append(like_pat)
        else:
            clauses.append("subtitle_lan = ?")
            params.append(clean_source_lan)
        if include_asr_empty:
            clauses.append("subtitle_status IN ('ok', 'asr_empty')")
        else:
            clauses.append("subtitle_status = 'ok'")
        if target_subtitle_lan and not include_ok_force:
            clauses.append("subtitle_lan != ?")
            params.append(target_subtitle_lan)
    elif eff_mode == "legacy":
        clauses.append("subtitle_status = 'ok'")
        clauses.append("subtitle_lan = 'asr-large-v3-turbo'")
    elif eff_mode == "whisper":
        whisper_match = (
            "(subtitle_status = 'ok' AND ("
            "subtitle_lan LIKE 'asr-large-%' "
            "OR subtitle_lan LIKE 'asr-v2-%' "
            "OR subtitle_lan LIKE 'asr-whisper-%' "
            "OR subtitle_lan IN ('asr-medium', 'asr-small', 'asr-base', 'asr-tiny') "
            "OR EXISTS (SELECT 1 FROM subtitles s WHERE s.bvid = videos.bvid AND s.page = videos.page AND s.source = 'asr_whisper')"
            "))"
        )
        if include_asr_empty:
            clauses.append(f"({whisper_match} OR subtitle_status = 'asr_empty')")
        else:
            clauses.append(whisper_match)
        if target_subtitle_lan and not include_ok_force:
            clauses.append("NOT (subtitle_status = 'ok' AND subtitle_lan = ?)")
            params.append(target_subtitle_lan)
    elif eff_mode == "asr_all":
        if include_asr_empty:
            clauses.append("((subtitle_status = 'ok' AND subtitle_lan LIKE 'asr%') OR subtitle_status = 'asr_empty')")
        else:
            clauses.append("subtitle_status = 'ok'")
            clauses.append("subtitle_lan LIKE 'asr%'")
        if target_subtitle_lan and not include_ok_force:
            clauses.append("NOT (subtitle_status = 'ok' AND subtitle_lan = ?)")
            params.append(target_subtitle_lan)
    elif eff_mode == "official_fuse":
        clauses.append("subtitle_status = 'ok'")
        clauses.append("subtitle_lan != ''")
        clauses.append("subtitle_lan NOT LIKE 'asr%'")
        if not include_ok_force:
            clauses.append("subtitle_lan NOT LIKE 'fused-%'")
    elif eff_mode == "all":
        if include_asr_empty:
            clauses.append("subtitle_status IN ('ok', 'no_subtitle', 'asr_empty')")
        else:
            clauses.append("subtitle_status IN ('ok', 'no_subtitle')")
        if target_subtitle_lan and not include_ok_force:
            clauses.append("NOT (subtitle_status = 'ok' AND subtitle_lan = ?)")
            params.append(target_subtitle_lan)
    elif not include_ok_force:
        if include_asr_empty:
            clauses.append("subtitle_status IN ('no_subtitle', 'asr_empty')")
        else:
            clauses.append("subtitle_status = 'no_subtitle'")

    if bvid:
        clauses.append("bvid = ?")
        params.append(bvid.strip())
    elif target_parts:
        pair_clauses: List[str] = []
        for tbvid, tpage in target_parts:
            pair_clauses.append("(bvid = ? AND page = ?)")
            params.append(str(tbvid).strip())
            params.append(int(tpage))
        clauses.append("(" + " OR ".join(pair_clauses) + ")")
    else:
        # 批量自动补录跳过已隐藏/已换源的旧场次，避免重复请求已失效视频
        clauses.append("is_visible = 1")
    if page is not None:
        clauses.append("page = ?")
        params.append(int(page))
    if up_name:
        clauses.append("up_name = ?")
        params.append(up_name.strip())
    if date_from:
        clauses.append("pub_date >= ?")
        params.append(date_from.strip())
    if date_to:
        clauses.append("pub_date <= ?")
        params.append(date_to.strip())
    if min_duration > 0:
        clauses.append("(duration_sec = 0 OR duration_sec >= ?)")
        params.append(int(min_duration))
    if max_duration is not None and max_duration > 0:
        clauses.append("duration_sec <= ?")
        params.append(int(max_duration))

    order_sql = (
        "ORDER BY CASE WHEN duration_sec > 0 THEN duration_sec ELSE 999999 END ASC, pub_date DESC"
        if shortest_first
        else "ORDER BY pub_date DESC, bvid DESC, page ASC"
    )
    limit_sql = "LIMIT ?" if (limit is not None and limit > 0) else ""
    if limit_sql:
        params.append(int(limit))

    sql = f"SELECT * FROM videos WHERE {' AND '.join(clauses)} {order_sql} {limit_sql}"
    with db.session() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def list_no_subtitle_targets(
    db: CorpusDB,
    *,
    bvid: Optional[str] = None,
    page: Optional[int] = None,
    up_name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    min_duration: int = 15,
    max_duration: Optional[int] = None,
    shortest_first: bool = False,
    limit: Optional[int] = 5,
    include_ok_force: bool = False,
    retranscribe_legacy_asr: bool = False,
    retranscribe_mode: str = "none",
    source_lan: Optional[str] = None,
    target_subtitle_lan: Optional[str] = None,
    include_asr_empty: bool = False,
) -> List[Dict[str, Any]]:
    """向后兼容别名，委托至 list_asr_targets."""
    return list_asr_targets(
        db,
        bvid=bvid,
        page=page,
        up_name=up_name,
        date_from=date_from,
        date_to=date_to,
        min_duration=min_duration,
        max_duration=max_duration,
        shortest_first=shortest_first,
        limit=limit,
        include_ok_force=include_ok_force,
        retranscribe_legacy_asr=retranscribe_legacy_asr,
        retranscribe_mode=retranscribe_mode,
        source_lan=source_lan,
        target_subtitle_lan=target_subtitle_lan,
        include_asr_empty=include_asr_empty,
    )


@dataclass
class _PreparedAudioJob:
    idx: int
    total: int
    video: Dict[str, Any]
    cid: int
    wav_path: Optional[Path] = None
    dl_mb: float = 0.0
    prep_sec: float = 0.0
    error: Optional[str] = None
    precomputed_chunks: Optional[List[Tuple[float, float, Any]]] = None
    precomputed_spans: Optional[List[Tuple[float, float]]] = None
    prefetched_official_subs: Optional[List[Dict[str, Any]]] = None
    prefetched_official_lan: str = ""


def run_asr_backfill(
    db: CorpusDB,
    config: AppConfig,
    *,
    bvid: Optional[str] = None,
    page: Optional[int] = None,
    up_name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = 5,
    min_duration: int = 15,
    max_duration: Optional[int] = None,
    shortest_first: bool = False,
    force: bool = False,
    retranscribe_legacy_asr: bool = False,
    retranscribe_mode: str = "none",
    source_lan: Optional[str] = None,
    include_asr_empty: bool = False,
    fuse_official: bool = False,
    engine: str = "qwen3",
    model_name: Optional[str] = None,
    aligner_model_name: Optional[str] = DEFAULT_QWEN3_ALIGNER,
    device: str = "auto",
    compute_type: str = "auto",
    batch_size: Optional[int] = None,
    beam_size: int = 2,
    word_timestamps: bool = True,
    chunk_length: Optional[int] = None,
    max_new_tokens: int = 512,
    qwen_backend: str = "auto",
    vllm_url: Optional[str] = None,
    gpu_memory_utilization: Optional[float] = None,
    workers: int = 1,
    prefetch: int = 2,
    shard_index: int = 0,
    shard_total: int = 1,
    use_hf_mirror: bool = False,
    keep_audio: bool = False,
    target_parts: Optional[Sequence[Tuple[str, int]]] = None,
    progress_cb: Optional[ProgressCallback] = None,
    engine_factory: Optional[Callable[[], BaseAsrEngine]] = None,
) -> AsrBackfillSummary:
    """多线程流水线执行音频提取 + 本地 GPU ASR（Qwen3-ASR / Whisper）补录或重推理并入库."""
    db.init_db()
    run_id = uuid.uuid4().hex[:12]
    wall_t0 = time.perf_counter()

    emit_lock = threading.Lock()
    emit_broken = False

    def emit(msg: str) -> None:
        nonlocal emit_broken
        if progress_cb and not emit_broken:
            with emit_lock:
                if emit_broken:
                    return
                try:
                    progress_cb(msg)
                except (BrokenPipeError, OSError):
                    # 父进程（如本地 Web 运维台）重启导致 stdout 管道关闭时静默降级，
                    # 保证后台 GPU 推理与落库继续执行，不被 print/flush 异常打崩。
                    emit_broken = True

    eff_engine = normalize_asr_engine(engine)
    resolved_model = resolve_model_name(eff_engine, model_name)
    target_subtitle_lan = resolve_asr_subtitle_lan(
        eff_engine, resolved_model, word_timestamps=word_timestamps
    )
    eff_retrans_mode = str(retranscribe_mode or "none").strip().lower()
    if retranscribe_legacy_asr and eff_retrans_mode == "none":
        eff_retrans_mode = "legacy"
    eff_fuse_official = bool(fuse_official or eff_retrans_mode == "official_fuse")
    if eff_fuse_official and eff_retrans_mode == "none" and not (source_lan and source_lan.strip()):
        eff_retrans_mode = "official_fuse"
    should_replace = bool(
        force
        or retranscribe_legacy_asr
        or eff_retrans_mode != "none"
        or eff_fuse_official
        or (source_lan and source_lan.strip())
    )

    targets = list_asr_targets(
        db,
        bvid=bvid,
        page=page,
        up_name=up_name,
        date_from=date_from,
        date_to=date_to,
        days=days,
        min_duration=min_duration,
        max_duration=max_duration,
        shortest_first=shortest_first,
        limit=limit,
        include_ok_force=force,
        retranscribe_legacy_asr=retranscribe_legacy_asr,
        retranscribe_mode=eff_retrans_mode,
        source_lan=source_lan,
        target_subtitle_lan=target_subtitle_lan,
        include_asr_empty=include_asr_empty,
        fuse_official=eff_fuse_official,
        target_parts=target_parts,
    )
    eff_shard_total = max(1, int(shard_total))
    eff_shard_index = int(shard_index) % eff_shard_total
    if eff_shard_total > 1:
        targets = [t for i, t in enumerate(targets) if i % eff_shard_total == eff_shard_index]

    if not targets:
        mode_desc = f"mode={eff_retrans_mode}" if eff_retrans_mode != "none" else "无字幕待补录"
        emit(
            f"[分片 {eff_shard_index + 1}/{eff_shard_total}] 当前没有符合条件（{mode_desc}, target={target_subtitle_lan}）的分 P 需要处理。"
        )
        return AsrBackfillSummary(
            run_id=run_id,
            engine=eff_engine,
            model=resolved_model,
            subtitle_lan=target_subtitle_lan,
            retranscribe_mode=eff_retrans_mode,
            device=device,
            workers=workers,
            prefetch=prefetch,
            candidates=0,
        )

    _silence_third_party_asr_loggers()
    eff_workers = max(1, min(int(workers), len(targets)))
    eff_prefetch = max(1, min(int(prefetch), len(targets)))
    shard_tag = (
        f"[分片 {eff_shard_index + 1}/{eff_shard_total}] " if eff_shard_total > 1 else ""
    )
    action_label = "重推理升级" if should_replace else "无字幕补录"

    emit(
        f"{shard_tag}共选中 {len(targets)} 个待{action_label}分 P | "
        f"加载 {eff_workers} 个 GPU Worker (engine={eff_engine}, model={resolved_model}, "
        f"target_lan={target_subtitle_lan}, mode={eff_retrans_mode}, prefetch={eff_prefetch})..."
    )
    engines: List[BaseAsrEngine] = []
    for _ in range(eff_workers):
        if engine_factory is not None:
            eng = engine_factory()
        else:
            eng = create_asr_engine(
                engine=eff_engine,
                model_name=resolved_model,
                aligner_model_name=aligner_model_name,
                device=device,
                compute_type=compute_type,
                batch_size=batch_size,
                beam_size=beam_size,
                word_timestamps=word_timestamps,
                chunk_length=chunk_length,
                max_new_tokens=max_new_tokens,
                use_hf_mirror=use_hf_mirror,
                qwen_backend=qwen_backend,
                vllm_url=vllm_url,
                gpu_memory_utilization=gpu_memory_utilization,
            )
        engines.append(eng)
    actual_device = engines[0].device
    actual_lan = engines[0].subtitle_lan
    dyn_hint = ""
    if isinstance(engines[0], LocalQwen3AsrEngine):
        if engines[0].backend == "vllm-http":
            al_mode = "服务端对齐" if engines[0].vllm_server_has_aligner else "本地GPU对齐"
            dyn_hint = (
                f" | 后端: vllm-http ({engines[0].vllm_url}, {al_mode}), "
                f"宏批={engines[0].vllm_macro_batch_size}块"
            )
        elif engines[0].backend == "vllm":
            dyn_hint = (
                f" | 后端: vllm (gpu_util={engines[0].gpu_memory_utilization}), "
                f"宏批={engines[0].vllm_macro_batch_size}块"
            )
        else:
            dyn_hint = (
                f" | 动态分桶: max_batch={engines[0].max_dynamic_batch_size}, "
                f"budget={engines[0].padded_audio_budget_sec:.0f}s"
            )
    emit(
        f"全部 {eff_workers} 个 Worker 就绪！引擎: {engines[0].engine_name} ({engines[0].model_name}) | "
        f"设备: {actual_device} ({engines[0].compute_type}) | 标记: {actual_lan}{dyn_hint} | 开启 {eff_prefetch} 路预取流水线..."
    )

    summary = AsrBackfillSummary(
        run_id=run_id,
        engine=engines[0].engine_name,
        model=engines[0].model_name,
        subtitle_lan=actual_lan,
        retranscribe_mode=eff_retrans_mode,
        device=actual_device,
        workers=eff_workers,
        prefetch=eff_prefetch,
        candidates=len(targets),
    )
    summary_lock = threading.Lock()
    stop_event = threading.Event()
    inference_healthy = threading.Event()
    inference_healthy.set()
    consecutive_vllm_failures = 0
    max_consecutive_vllm_failures = 2

    def _on_vllm_health_change(healthy: bool) -> None:
        if healthy:
            inference_healthy.set()
        else:
            inference_healthy.clear()

    def _drain_ready_queue() -> None:
        while True:
            try:
                rem = ready_q.get_nowait()
            except queue.Empty:
                break
            if rem is not None and not keep_audio and rem.wav_path and rem.wav_path.exists():
                try:
                    rem.wav_path.unlink()
                except OSError:
                    pass

    tmp_base = configure_local_cache_dirs()
    # 单进程启动时清理残留目录；多进程分片时各自使用独立 PID 目录，互不干扰
    if eff_shard_total == 1:
        for stale in tmp_base.glob("zj_asr_*"):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=f"zj_asr_p{os.getpid()}_", dir=str(tmp_base)))
    input_q: queue.Queue[Optional[Tuple[int, Dict[str, Any]]]] = queue.Queue()
    # 预取队列仅缓存轻量 (start, end) 时间戳区间 (~5KB/场) + 磁盘 WAV 路径，限制最多缓冲 eff_workers 场，
    # 彻底消除多场 2h+ float32 音频同时驻留撑爆 Windows 虚拟内存的风险。
    ready_q: queue.Queue[Optional[_PreparedAudioJob]] = queue.Queue(
        maxsize=max(1, eff_workers)
    )

    for idx, v in enumerate(targets, start=1):
        input_q.put((idx, v))
    for _ in range(eff_prefetch):
        input_q.put(None)

    def _put_ready_job(job: _PreparedAudioJob) -> bool:
        while not stop_event.is_set():
            try:
                ready_q.put(job, timeout=0.5)
                return True
            except queue.Full:
                continue
        if not keep_audio and job.wav_path and job.wav_path.exists():
            try:
                job.wav_path.unlink()
            except OSError:
                pass
        return False

    def _prefetch_worker(pf_id: int) -> None:
        with BilibiliClient(
            cookie=config.bilibili_cookie,
            delay=max(0.8, config.request_delay),
            jitter=config.request_jitter,
            max_retries=config.max_retries,
        ) as bili:
            while not stop_event.is_set():
                # 若 vLLM 推理服务正在自愈恢复，暂停新下载，避免持续空转预取占用磁盘与带宽
                while not inference_healthy.is_set() and not stop_event.is_set():
                    inference_healthy.wait(timeout=0.5)
                if stop_event.is_set():
                    break
                try:
                    item = input_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                idx, v = item
                cur_bvid = str(v["bvid"])
                cur_page = int(v["page"])
                cur_cid = int(v.get("cid") or 0)
                cur_up = str(v["up_name"])
                cur_dur = int(v.get("duration_sec") or 0)
                cur_title = str(v.get("title") or "")

                raw_audio_path = tmp_root / f"pf{pf_id}_{cur_bvid}_p{cur_page}.m4a"
                wav_path = tmp_root / f"pf{pf_id}_{cur_bvid}_p{cur_page}.wav"
                t0 = time.perf_counter()
                try:
                    if cur_cid <= 0:
                        vinfo = bili.get_video_info(cur_bvid)
                        matched = [p for p in vinfo.pages if p.page == cur_page]
                        if not matched:
                            raise RuntimeError(f"无法获取分 P {cur_page} 的 cid")
                        cur_cid = matched[0].cid

                    prefetched_official_subs: Optional[List[Dict[str, Any]]] = None
                    prefetched_official_lan = ""
                    if eff_fuse_official and _is_fused_subtitle_lan(v.get("subtitle_lan")):
                        tracks = bili.list_subtitle_tracks(cur_bvid, cur_cid)
                        chosen_track = bili.pick_subtitle_track(tracks)
                        if chosen_track is None:
                            raise RuntimeError(
                                f"重融已融合分 P 时未获取到 B 站官方字幕轨 (bvid={cur_bvid} P{cur_page})"
                            )
                        raw_official = bili.fetch_subtitle_json(chosen_track.subtitle_url)
                        cleaned_official = clean_bcc_payload(
                            raw_official,
                            up_name=cur_up,
                            pub_date=str(v.get("pub_date") or ""),
                        )
                        if not cleaned_official:
                            raise RuntimeError(
                                f"重融已融合分 P 时 B 站官方字幕轨 [{chosen_track.lan}] 清洗后为空"
                            )
                        off_src = (
                            "bilibili_ai"
                            if chosen_track.lan.startswith("ai-") or chosen_track.ai_type > 0
                            else "bilibili_cc"
                        )
                        prefetched_official_subs = [
                            {
                                "start_sec": it.start_sec,
                                "end_sec": it.end_sec,
                                "content": it.content,
                                "speaker_name": "",
                                "speaker_conf": 0.0,
                                "source": off_src,
                            }
                            for it in cleaned_official
                        ]
                        prefetched_official_lan = str(chosen_track.lan or "ai-zh")

                    urls = bili.get_audio_stream_urls(cur_bvid, cur_cid)
                    if not urls:
                        raise RuntimeError("playurl 未返回可用音频流地址")

                    if idx <= eff_prefetch:
                        emit(
                            f"[预取 {idx}/{len(targets)}] 下载并转码中: {cur_up} {cur_bvid} P{cur_page} "
                            f"({cur_dur/60:.1f}min) | {cur_title[:24]}"
                        )
                    bili.download_stream_file(urls, raw_audio_path, bvid=cur_bvid)
                    dl_mb = raw_audio_path.stat().st_size / (1024 * 1024)
                    convert_to_16k_wav(raw_audio_path, wav_path)
                    if not keep_audio and raw_audio_path.exists():
                        try:
                            raw_audio_path.unlink()
                        except OSError:
                            pass
                    pre_spans: Optional[List[Tuple[float, float]]] = None
                    vad_hint = ""
                    if isinstance(engines[0], LocalQwen3AsrEngine):
                        t_vad = time.perf_counter()
                        # 仅保存轻量的 (start_sec, end_sec) 时间区间（~5KB），立刻释放整片音频内存
                        pre_spans = segment_wav_spans_for_qwen3(
                            wav_path,
                            sample_rate=16000,
                            max_chunk_sec=float(engines[0].chunk_length),
                        )
                        vad_sec = time.perf_counter() - t_vad
                        vad_hint = f"+VAD {vad_sec:.1f}s/{len(pre_spans)}块"
                    prep_sec = time.perf_counter() - t0
                    if stop_event.is_set():
                        if not keep_audio and wav_path.exists():
                            try:
                                wav_path.unlink()
                            except OSError:
                                pass
                        break
                    emit(
                        f"[预取 {idx}/{len(targets)}] 就绪: {cur_up} {cur_bvid} P{cur_page} "
                        f"({cur_dur/60:.1f}min, {dl_mb:.1f}MB, 准备 {prep_sec:.1f}s{vad_hint}) | {cur_title[:24]}"
                    )
                    if not _put_ready_job(
                        _PreparedAudioJob(
                            idx=idx,
                            total=len(targets),
                            video=v,
                            cid=cur_cid,
                            wav_path=wav_path,
                            dl_mb=dl_mb,
                            prep_sec=prep_sec,
                            precomputed_spans=pre_spans,
                            prefetched_official_subs=prefetched_official_subs,
                            prefetched_official_lan=prefetched_official_lan,
                        )
                    ):
                        break
                except Exception as exc:
                    for f in (raw_audio_path, wav_path):
                        if f.exists():
                            try:
                                f.unlink()
                            except OSError:
                                pass
                    if not _put_ready_job(
                        _PreparedAudioJob(
                            idx=idx,
                            total=len(targets),
                            video=v,
                            cid=cur_cid,
                            error=_format_exc_brief(exc),
                        )
                    ):
                        break

    def _gpu_worker(w_id: int, eng: BaseAsrEngine) -> None:
        nonlocal consecutive_vllm_failures
        while not stop_event.is_set():
            try:
                job = ready_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if job is None:
                break
            v = job.video
            cur_bvid = str(v["bvid"])
            cur_page = int(v["page"])
            cur_up = str(v["up_name"])
            cur_title = str(v.get("title") or "")
            cur_dur = int(v.get("duration_sec") or 0)
            prev_lan = str(v.get("subtitle_lan") or "")

            if job.error or job.wav_path is None:
                msg = f"[W{w_id} {job.idx}/{job.total}] {cur_bvid} P{cur_page} 音频预取失败: {job.error}"
                emit(msg)
                with summary_lock:
                    summary.parts_failed += 1
                    summary.errors.append(msg)
                db.log_ingest(run_id, cur_bvid, cur_page, "failed", msg)
                continue

            try:
                prompt = eng.build_prompt(
                    up_name=cur_up,
                    title=cur_title,
                    pub_date=str(v.get("pub_date") or ""),
                    scene_type=str(v.get("scene_type") or ""),
                )
                transcribe_kwargs: Dict[str, Any] = {
                    "initial_prompt": prompt,
                    "language": "zh",
                    "up_name": cur_up,
                    "pub_date": str(v["pub_date"]),
                }
                if isinstance(eng, LocalQwen3AsrEngine):
                    transcribe_kwargs["language"] = eng.pick_language(
                        title=cur_title,
                        part_title=str(v.get("part_title") or ""),
                        default_language="zh",
                    )
                    transcribe_kwargs["progress_cb"] = emit
                    transcribe_kwargs["progress_label"] = f"[W{w_id} {job.idx}/{job.total}] {cur_up} {cur_bvid} P{cur_page}"
                    transcribe_kwargs["on_vllm_health_change"] = _on_vllm_health_change
                    transcribe_kwargs["stop_event"] = stop_event
                    if job.precomputed_spans is not None:
                        transcribe_kwargs["precomputed_spans"] = job.precomputed_spans
                    elif job.precomputed_chunks is not None:
                        transcribe_kwargs["precomputed_chunks"] = job.precomputed_chunks
                cleaned_items, asr_sec = eng.transcribe_file(
                    job.wav_path,
                    **transcribe_kwargs,
                )
                job.precomputed_chunks = None
                job.precomputed_spans = None
                with summary_lock:
                    consecutive_vllm_failures = 0
                eff_scene_type = str(v.get("scene_type") or "unknown")
                eff_scene_conf = float(v.get("scene_confidence") or 0.0)
                eff_scene_reason = str(v.get("scene_reason") or "")
                eff_scene_locked = int(v.get("scene_locked") or 0)
                if cleaned_items and eff_scene_type == "unknown" and eff_scene_locked == 0:
                    scene_res = classify_video_scene(
                        v,
                        [(it.start_sec, it.content) for it in cleaned_items],
                        config.members,
                        fallback_solo=True,
                    )
                    if scene_res.new_scene_type != "unknown":
                        eff_scene_type = scene_res.new_scene_type
                        eff_scene_conf = scene_res.confidence
                        eff_scene_reason = json.dumps(
                            {
                                "reasons": scene_res.reasons,
                                "detected_other_members": scene_res.detected_members,
                            },
                            ensure_ascii=False,
                        )
                prev_status = str(v.get("subtitle_status") or "")
                prev_vp = str(v.get("voiceprint_status") or "")
                is_refuse_existing = bool(
                    eff_fuse_official
                    and prev_status == "ok"
                    and _is_fused_subtitle_lan(prev_lan)
                    and job.prefetched_official_subs
                )
                will_fuse_official = bool(
                    eff_fuse_official
                    and prev_status == "ok"
                    and (_is_official_subtitle_lan(prev_lan) or is_refuse_existing)
                )

                eff_subtitle_lan = eng.subtitle_lan
                eff_extra_meta: Any = str(v.get("extra_meta") or "{}")
                eff_vp_status = ""
                fusion_note = ""

                if will_fuse_official:
                    from .subtitle_fusion import (
                        FUSED_SUBTITLE_LAN,
                        FUSED_SUBTITLE_SOURCE,
                        fuse_qwen3_and_official_subtitles,
                    )

                    with db.session() as conn:
                        prev_db_rows = [
                            dict(r)
                            for r in conn.execute(
                                """
                                SELECT start_sec, end_sec, content, speaker_name, speaker_conf, source
                                  FROM subtitles
                                 WHERE bvid = ? AND page = ?
                                 ORDER BY start_sec ASC, end_sec ASC
                                """,
                                (cur_bvid, cur_page),
                            ).fetchall()
                        ]
                    if is_refuse_existing:
                        existing_official = list(job.prefetched_official_subs or [])
                        official_lan_used = job.prefetched_official_lan or "ai-zh"
                        speaker_donors = prev_db_rows
                    else:
                        existing_official = prev_db_rows
                        official_lan_used = prev_lan
                        speaker_donors = None

                    if existing_official and not cleaned_items:
                        emit(
                            f"[W{w_id} 跳过空融合 {job.idx}/{job.total}] {cur_up} {cur_bvid} P{cur_page} "
                            f"Qwen3 识别为空，保留原有字幕 [{prev_lan} {len(prev_db_rows)}条]"
                        )
                        with summary_lock:
                            summary.parts_empty += 1
                            summary.total_audio_sec += cur_dur
                            summary.total_asr_sec = round(summary.total_asr_sec + asr_sec, 2)
                        db.log_ingest(
                            run_id,
                            cur_bvid,
                            cur_page,
                            "skipped",
                            f"official_fuse_keep_official engine={eng.engine_name} prev={prev_lan}({len(prev_db_rows)}) qwen_empty",
                        )
                        continue

                    if existing_official:
                        qwen_dicts = [
                            {
                                "start_sec": it.start_sec,
                                "end_sec": it.end_sec,
                                "content": it.content,
                                "speaker_name": "",
                                "speaker_conf": 0.0,
                                "source": eng.subtitle_source,
                            }
                            for it in cleaned_items
                        ]
                        fused_dicts, fstats = fuse_qwen3_and_official_subtitles(
                            qwen_dicts,
                            existing_official,
                            up_name=cur_up,
                            pub_date=str(v["pub_date"]),
                            scene_type=eff_scene_type,
                            speaker_donors=speaker_donors,
                        )
                        rows = [
                            SubtitleRow(
                                up_name=cur_up,
                                bvid=cur_bvid,
                                page=cur_page,
                                pub_date=str(v["pub_date"]),
                                start_sec=r["start_sec"],
                                end_sec=r["end_sec"],
                                content=r["content"],
                                scene_type=eff_scene_type,
                                speaker_name=str(r.get("speaker_name") or ""),
                                speaker_conf=float(r.get("speaker_conf") or 0.0),
                                is_visible=int(v.get("is_visible", 1)),
                                source=str(r.get("source") or FUSED_SUBTITLE_SOURCE),
                            )
                            for r in fused_dicts
                        ]
                        eff_subtitle_lan = FUSED_SUBTITLE_LAN
                        # 原场次已做过声纹时：单播直接继承全部发言人免重跑；多人场仅当存在跨发言人边界或未继承行时才清空待重跑
                        if (
                            prev_vp == "ok"
                            and fstats.speakers_unlabeled == 0
                            and (eff_scene_type == "solo" or fstats.speakers_ambiguous == 0)
                        ):
                            eff_vp_status = "ok"
                        meta_dict = _parse_extra_meta(v.get("extra_meta"))
                        meta_dict["subtitle_fusion"] = {
                            "qwen_lan": eng.subtitle_lan,
                            "official_lan": official_lan_used,
                            "qwen_kept": fstats.qwen_kept,
                            "official_gap_filled": fstats.official_gap_filled,
                            "official_singing_kept": fstats.official_singing_kept,
                            "official_music_dropped": fstats.official_music_dropped,
                            "official_profanity_dropped": fstats.official_profanity_dropped,
                            "singing_regions": fstats.singing_regions,
                            "qwen_hotword_protected": fstats.qwen_hotword_protected,
                            "official_homophone_deduped": fstats.official_homophone_deduped,
                            "speakers_inherited": fstats.speakers_inherited,
                            "voiceprint_preserved": eff_vp_status == "ok",
                            "fused_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                        eff_extra_meta = meta_dict
                        vp_tag = ",声纹继承免重跑" if eff_vp_status == "ok" else ",声纹待补跑"
                        extra_guard_tag = ""
                        if fstats.qwen_hotword_protected > 0:
                            extra_guard_tag += f",热词护栏:{fstats.qwen_hotword_protected}"
                        if fstats.official_homophone_deduped > 0:
                            extra_guard_tag += f",同音去重:{fstats.official_homophone_deduped}"
                        fusion_note = (
                            f" (Q:{fstats.qwen_kept}+补漏:{fstats.official_gap_filled}"
                            f"+演唱:{fstats.official_singing_kept}-乱码:{fstats.official_music_dropped}"
                            f"{extra_guard_tag}{vp_tag})"
                        )
                    else:
                        will_fuse_official = False

                if not will_fuse_official:
                    rows = [
                        SubtitleRow(
                            up_name=cur_up,
                            bvid=cur_bvid,
                            page=cur_page,
                            pub_date=str(v["pub_date"]),
                            start_sec=it.start_sec,
                            end_sec=it.end_sec,
                            content=it.content,
                            scene_type=eff_scene_type,
                            is_visible=int(v.get("is_visible", 1)),
                            source=eng.subtitle_source,
                        )
                        for it in cleaned_items
                    ]

                vid_rec = VideoRecord(
                    bvid=cur_bvid,
                    page=cur_page,
                    cid=job.cid,
                    up_uid=v.get("up_uid"),
                    up_name=cur_up,
                    raw_up_name=str(v.get("raw_up_name") or ""),
                    title=cur_title,
                    part_title=str(v.get("part_title") or ""),
                    pub_date=str(v["pub_date"]),
                    pub_ts=int(v.get("pub_ts") or 0),
                    duration_sec=cur_dur,
                    subtitle_lan=eff_subtitle_lan,
                    subtitle_status="ok" if rows else "asr_empty",
                    line_count=len(rows),
                    scene_type=eff_scene_type,
                    scene_confidence=eff_scene_conf,
                    scene_reason=eff_scene_reason,
                    scene_locked=eff_scene_locked,
                    voiceprint_status=eff_vp_status,
                    is_visible=int(v.get("is_visible", 1)),
                    extra_meta=eff_extra_meta,
                )

                inserted, _dup = db.save_video_and_subtitles(
                    vid_rec, rows, replace_existing=should_replace
                )
                rtf = (cur_dur / asr_sec) if (cur_dur > 0 and asr_sec > 0) else 0.0
                with summary_lock:
                    summary.total_audio_sec += cur_dur
                    summary.total_asr_sec = round(summary.total_asr_sec + asr_sec, 2)
                    summary.lines_inserted += inserted
                    if rows:
                        summary.parts_ok += 1
                        if will_fuse_official:
                            summary.parts_fused += 1
                    else:
                        summary.parts_empty += 1
                    done_cnt = summary.parts_ok + summary.parts_empty + summary.parts_failed

                upgrade_hint = (
                    f" [{prev_lan} -> {eff_subtitle_lan}]"
                    if (should_replace and prev_lan)
                    else f" [{eff_subtitle_lan}]"
                )
                if rows:
                    action_tag = "融合完成" if will_fuse_official else "完成"
                    emit(
                        f"[W{w_id} {action_tag} {done_cnt}/{job.total}] {cur_up} {cur_bvid} P{cur_page} "
                        f"({cur_dur/60:.1f}m){upgrade_hint} -> +{inserted}条{fusion_note} | 推理 {asr_sec:.1f}s ({rtf:.1f}x)"
                    )
                    db.log_ingest(
                        run_id,
                        cur_bvid,
                        cur_page,
                        "ok",
                        f"engine={eng.engine_name} lan={eff_subtitle_lan} prev={prev_lan} inserted={inserted} sec={asr_sec:.1f}{fusion_note}",
                    )
                else:
                    emit(
                        f"[W{w_id} 空语音 {done_cnt}/{job.total}] {cur_up} {cur_bvid} P{cur_page} "
                        f"({cur_dur/60:.1f}m){upgrade_hint} -> 标记 asr_empty (耗时 {asr_sec:.1f}s)"
                    )
                    db.log_ingest(
                        run_id,
                        cur_bvid,
                        cur_page,
                        "asr_empty",
                        f"engine={eng.engine_name} lan={eng.subtitle_lan} empty",
                    )
            except Exception as exc:
                msg = f"[W{w_id} {job.idx}/{job.total}] {cur_bvid} P{cur_page} GPU 推理失败: {_format_exc_brief(exc)}"
                emit(msg)
                trip_breaker = False
                with summary_lock:
                    summary.parts_failed += 1
                    summary.errors.append(msg)
                    if isinstance(exc, VllmServiceUnavailableError):
                        consecutive_vllm_failures += 1
                        if consecutive_vllm_failures >= max_consecutive_vllm_failures:
                            trip_breaker = True
                db.log_ingest(run_id, cur_bvid, cur_page, "failed", msg)
                if trip_breaker:
                    emit(
                        f"[自动熔断] 连续 {max_consecutive_vllm_failures} 场调用 WSL2 vLLM 推理服务均不可达且等待自愈超时，"
                        f"已安全停止本次任务以防无效消耗队列！请检查 启动WSL2_vLLM推理服务.bat 后重新启动（已完成场次自动跳过）。"
                    )
                    stop_event.set()
                    inference_healthy.set()
            finally:
                if not keep_audio and job.wav_path and job.wav_path.exists():
                    try:
                        job.wav_path.unlink()
                    except OSError:
                        pass

    pf_threads = [
        threading.Thread(target=_prefetch_worker, args=(i + 1,), daemon=True)
        for i in range(eff_prefetch)
    ]
    gpu_threads = [
        threading.Thread(target=_gpu_worker, args=(i + 1, engines[i]), daemon=True)
        for i in range(eff_workers)
    ]

    try:
        for t in pf_threads:
            t.start()
        for t in gpu_threads:
            t.start()

        while any(t.is_alive() for t in pf_threads):
            if not any(t.is_alive() for t in gpu_threads):
                # 全部 GPU 推理线程均已退出时，立即置位 stop_event 并排空队列，
                # 唤醒阻塞在 ready_q.put 的预取线程，彻底杜绝僵尸进程死锁。
                stop_event.set()
                inference_healthy.set()
                _drain_ready_queue()
                break
            for t in pf_threads:
                if t.is_alive():
                    t.join(timeout=0.25)
        for _ in range(eff_workers):
            while not stop_event.is_set():
                if not any(t.is_alive() for t in gpu_threads):
                    stop_event.set()
                    break
                try:
                    ready_q.put(None, timeout=0.5)
                    break
                except queue.Full:
                    continue
        for t in gpu_threads:
            while t.is_alive():
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        stop_event.set()
        inference_healthy.set()
        raise
    finally:
        stop_event.set()
        inference_healthy.set()
        _drain_ready_queue()
        for t in pf_threads:
            t.join(timeout=3.0)
        for t in gpu_threads:
            t.join(timeout=3.0)
        _drain_ready_queue()
        if not keep_audio:
            shutil.rmtree(tmp_root, ignore_errors=True)
        summary.wall_sec = round(time.perf_counter() - wall_t0, 2)

    return summary


def resplit_legacy_asr(
    db: CorpusDB,
    *,
    max_chars: int = 22,
    dry_run: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """对现有数据库里的所有旧 ASR 字幕执行多级智能重断句 + 异常符号清理（纯 CPU 几秒完成，无需重跑 GPU）."""
    from .tokenizer import tokenize_for_fts

    t0 = time.perf_counter()

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    with db.session() as conn:
        parts = conn.execute(
            """
            SELECT bvid, page, up_name, pub_date, scene_type, is_visible
              FROM videos
             WHERE subtitle_lan LIKE 'asr%' AND subtitle_status = 'ok'
             ORDER BY pub_date DESC, bvid DESC, page ASC
            """
        ).fetchall()

    parts_modified = 0
    rows_before_total = 0
    rows_after_total = 0

    for idx, p in enumerate(parts, start=1):
        bvid = str(p["bvid"])
        page = int(p["page"])
        up_name = str(p["up_name"])
        pub_date = str(p["pub_date"])

        with db.session() as conn:
            orig_rows = conn.execute(
                """
                SELECT start_sec, end_sec, content, scene_type, is_visible, source,
                       speaker_name, speaker_conf
                  FROM subtitles
                 WHERE bvid = ? AND page = ?
                 ORDER BY start_sec ASC, id ASC
                """,
                (bvid, page),
            ).fetchall()

            rows_before_total += len(orig_rows)
            new_rows: List[Tuple[Any, ...]] = []
            seen: set[Tuple[float, float, str]] = set()
            changed = False

            for r in orig_rows:
                s0 = float(r["start_sec"])
                e0 = float(r["end_sec"])
                txt = str(r["content"] or "")
                sc = str(r["scene_type"])
                vis = int(r["is_visible"])
                src = str(r["source"])
                spk = str(r["speaker_name"] or "")
                spk_conf = round(float(r["speaker_conf"] or 0.0), 3)

                if is_manual_subtitle_source(src):
                    ns, ne = normalize_timestamp(s0, e0)
                    key = (ns, ne, txt)
                    if key not in seen:
                        seen.add(key)
                        new_rows.append(
                            (
                                up_name,
                                bvid,
                                page,
                                pub_date,
                                ns,
                                ne,
                                txt,
                                tokenize_for_fts(txt),
                                sc,
                                spk,
                                spk_conf,
                                vis,
                                src,
                            )
                        )
                    continue

                pieces = _split_text_proportionally(s0, e0, txt, max_chars=max_chars)
                if len(pieces) != 1 or (pieces and pieces[0][2] != txt):
                    changed = True

                for ps, pe, pt in pieces:
                    cleaned = clean_subtitle_text(
                        pt, up_name=up_name, pub_date=pub_date
                    )
                    if is_noise_line(cleaned, drop_music_tags=True):
                        changed = True
                        continue
                    ns, ne = normalize_timestamp(ps, pe)
                    key = (ns, ne, cleaned)
                    if key in seen:
                        continue
                    seen.add(key)
                    new_rows.append(
                        (
                            up_name,
                            bvid,
                            page,
                            pub_date,
                            ns,
                            ne,
                            cleaned,
                            tokenize_for_fts(cleaned),
                            sc,
                            spk,
                            spk_conf,
                            vis,
                            src,
                        )
                    )

            if len(new_rows) >= 2:
                try:
                    from .lyric_corrector import correct_part_lyrics

                    lyric_items = [(float(r[4]), float(r[5]), str(r[6])) for r in new_rows]
                    fixed_texts, lyric_edits = correct_part_lyrics(lyric_items)
                    if lyric_edits:
                        updated_rows: List[Tuple[Any, ...]] = []
                        any_lyric_changed = False
                        for idx_r, r in enumerate(new_rows):
                            if is_manual_subtitle_source(r[12]):
                                updated_rows.append(r)
                                continue
                            new_txt = fixed_texts[idx_r]
                            if new_txt != r[6]:
                                any_lyric_changed = True
                            updated_rows.append(
                                (
                                    r[0],
                                    r[1],
                                    r[2],
                                    r[3],
                                    r[4],
                                    r[5],
                                    new_txt,
                                    tokenize_for_fts(new_txt),
                                    r[8],
                                    r[9],
                                    r[10],
                                    r[11],
                                    r[12],
                                )
                            )
                        if any_lyric_changed:
                            changed = True
                            new_rows = updated_rows
                except Exception:
                    pass

            rows_after_total += len(new_rows)
            if changed:
                parts_modified += 1
                if not dry_run:
                    conn.execute(
                        "DELETE FROM subtitles WHERE bvid = ? AND page = ?",
                        (bvid, page),
                    )
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO subtitles (
                            up_name, bvid, page, pub_date,
                            start_sec, end_sec, content, content_fts,
                            scene_type, speaker_name, speaker_conf, is_visible, source
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        new_rows,
                    )
                    actual = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?",
                            (bvid, page),
                        ).fetchone()[0]
                    )
                    conn.execute(
                        """
                        UPDATE videos
                           SET line_count = ?,
                               updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                         WHERE bvid = ? AND page = ?
                        """,
                        (actual, bvid, page),
                    )

        if idx % 100 == 0 or idx == len(parts):
            emit(
                f"[重断句 {idx}/{len(parts)}] 改动分P: {parts_modified} | "
                f"行数: {rows_before_total:,} -> {rows_after_total:,}"
            )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "dry_run": dry_run,
        "asr_parts_scanned": len(parts),
        "parts_modified": parts_modified,
        "rows_before": rows_before_total,
        "rows_after": rows_after_total,
        "elapsed_sec": elapsed,
    }
