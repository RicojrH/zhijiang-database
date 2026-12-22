"""Qwen3-ASR 与 B 站官方 AI 字幕（ai-zh）互补融合模块.

融合策略（面向直播回放语料）：
  1. 以 Qwen3-ASR v2 作为口语主轨（带自然中文标点、专有名词更准、免疫纯英文/BGM 幻觉）；
  2. 自动识别官方字幕中的 `♪` 音乐簇：
     - 丢弃低中文占比的 BGM / 外语乱码幻觉簇（如 `♪ Green green dp... ♪`）；
     - 保留高中文占比的真实中文演唱簇（如《只对你有感觉》/ 结尾曲），在官方歌词覆盖明显更完整时优先采用官方演唱轨；
  3. 针对 Qwen3 因口语重复词（如“别别别别别别”“讨厌讨厌讨厌”）或 VAD 造成的漏段，
     从官方非音乐口语轨中按时间重叠 + 文本去重精准回填缺失句子，并保留原始声纹发言人标注；
  4. 写入 `subtitle_lan='fused-qwen3-ai-zh'`（非 `asr-` 前缀），避免后续 `check-official-subtitles` 再次盲目覆盖。
"""

from __future__ import annotations

import bisect
import difflib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .cleaner import clean_subtitle_text, is_noise_line, normalize_timestamp

FUSED_SUBTITLE_LAN = "fused-qwen3-ai-zh"
FUSED_SUBTITLE_SOURCE = "fused_qwen3_official"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_NORM_RE = re.compile(r"[^\u4e00-\u9fff0-9a-zA-Z]+")

# 枝江核心专有名词（按长度降序匹配，用于融合阶段衡量 Qwen3 与官方字幕的热词准确度，
# 防止 B 站官方无热词 AI 字幕覆盖掉 Qwen3 已经识别正确的专有名词）
_DOMAIN_HOTWORDS: Tuple[str, ...] = tuple(
    sorted(
        (
            "嘉然", "嘉然今天吃什么", "嘉心糖", "小嘉然", "王嘉然", "毕嘉然", "圣嘉然", "然然", "然宝", "然比", "然姐", "然总", "然部长", "然不长", "Diana", "蒂娜", "Dina", "戴安娜", "顿顿解馋", "玉米粑粑", "梗天使",
            "贝拉", "贝拉kira", "Bella", "贝极星", "小贝拉", "拉姐", "星宝", "冰山美人", "山药姐", "聪明二宝", "二宝老师", "枝江唯一的姐", "拉片有约",
            "乃琳", "乃琳Queen", "乃琳困", "Eileen", "小琳", "小琳得志", "困老师", "困困", "奶淇琳", "乃宝", "乃比", "乃姐", "琳宝", "琳总", "琳姐", "琳琳", "乃一工作室", "乃王木木", "乃老师",
            "向晚", "向晚大魔王", "Ava", "顶碗人", "小晚", "晚晚", "晚宝", "晚比", "晚总", "晚指导", "王向晚", "晚言晚语",
            "心宜", "心宜不是心仪", "心宜 Fiona", "Fiona", "心旷神宜", "心球仪", "宜宝", "小宜", "宜总", "宜姐", "球宝", "小心思", "小海豹", "今日宜心动", "沦陷讯号",
            "思诺", "思诺snow", "Gladys", "小海诺", "小海螺", "小螺", "诺宝", "小诺", "诺姐", "让风传递我的思念", "让海听见我的声音", "大狮子", "八老师", "爱七日",
            "枝江娱乐", "闪耀舞台", "枝江大学", "枝江学院", "枝江大楼", "枝江醋鱼", "枝江醋驼", "枝江", "a-soul", "asoul", "一个魂", "珈乐", "皇珈骑士", "王力口乐",
            "驼驼", "驼姐", "驼子", "姐姐驼", "企鹅驼", "领导驼", "妈妈驼", "导演驼", "剪辑驼", "A驼", "B驼", "驼老师", "阿草",
            "乃贝", "喜拉乃", "嘉晚饭", "糖瓷碗", "果丹皮", "憨次方", "晚贝乐然琳",
            "小作文", "切片man", "同接", "歌回", "单播", "双播", "电台回", "杂谈回", "B限", "企业势", "个人势", "箱推", "弹幕姬", "难绷", "绷不住", "嗑CP", "颜文字", "社牛", "现充", "地狱笑话", "管人痴",
            "桃源恋歌", "寄明月", "达拉崩吧", "黑魔法学院", "猫中毒", "传说的世界", "鸣潮", "爱弥斯", "千咲", "守岸人", "维里奈", "夏空", "战双", "帕弥什", "铁柱", "欧欧娜",
        ),
        key=len,
        reverse=True,
    )
)
_DOMAIN_HOTWORD_RE = re.compile(
    "|".join(re.escape(w) for w in _DOMAIN_HOTWORDS),
    re.IGNORECASE,
)

# 融合去重专用的同音/常见误识折叠表（仅用于比较两条邻近字幕是否说的是同一句话，
# 绝不直接改写输出正文）：避免官方字幕因时间偏移 + 专有名词错字（如“家人跑了” vs “嘉然跑了”、
# “假心它能飞” vs “嘉心糖能飞”）绕过字符相似度阈值并污染 Qwen3 正确结果。
_DEDUP_HOMOPHONE_MAP: Tuple[Tuple[str, str], ...] = tuple(
    sorted(
        (
            ("假心糖", "嘉心糖"), ("夹心糖", "嘉心糖"), ("家心糖", "嘉心糖"), ("加心糖", "嘉心糖"),
            ("佳心糖", "嘉心糖"), ("嘉新糖", "嘉心糖"), ("家新糖", "嘉心糖"), ("嘉欣糖", "嘉心糖"),
            ("嘉兴糖", "嘉心糖"), ("加星糖", "嘉心糖"), ("嘉兴堂", "嘉心糖"), ("假心它", "嘉心糖"), ("假心她", "嘉心糖"), ("假心他", "嘉心糖"),
            ("小家人", "小嘉然"), ("王家人", "王嘉然"), ("毕家人", "毕嘉然"),
            ("家人", "嘉然"), ("嘉人", "嘉然"), ("佳人", "嘉然"), ("家然", "嘉然"), ("加然", "嘉然"), ("佳然", "嘉然"),
            ("戴安娜", "Diana"), ("达安娜", "Diana"), ("贾安娜", "Diana"), ("大安娜", "Diana"), ("迪安娜", "Diana"),
            ("迪娜", "蒂娜"), ("丁娜", "蒂娜"), ("瑞平", "锐评"), ("骚皮", "臊皮"), ("塔飞", "塔菲"),
            ("林奈", "琳奈"), ("碎主", "岁主"), ("拉古纳", "拉古那"), ("卡提西亚", "卡提希娅"), ("卡迪西亚", "卡提希娅"),
            ("克莱塔", "珂莱塔"), ("黎纳西塔", "黎那汐塔"), ("里纳西塔", "黎那汐塔"), ("泰提斯", "泰缇斯"), ("泰迪斯", "泰缇斯"),
            ("星剧学院", "星炬学院"), ("路帕", "露帕"), ("七秋", "七丘"), ("坎特雷拉", "坎特蕾拉"), ("加贝丽娜", "嘉贝莉娜"),
            ("程霄山", "乘霄山"), ("城霄山", "乘霄山"), ("生骸", "声骸"), ("拉米亚", "拉弥亚"), ("七石", "七实"), ("灰鸭", "灰鸦"),
            ("中末地", "终末地"), ("佩利卡", "佩丽卡"), ("聂莫离", "聂莫黎"), ("哈弗克", "哈夫克"), ("思之歌", "丝之歌"),
            ("黄风谷", "黄枫谷"), ("陶哲", "陶喆"), ("徐嘉莹", "徐佳莹"), ("陈其贞", "陈绮贞"), ("米金玄师", "米津玄师"),
            ("冉宝", "然宝"), ("燃宝", "然宝"), ("染宝", "然宝"),
            ("冉姐", "然姐"), ("燃姐", "然姐"), ("染姐", "然姐"),
            ("冉总", "然总"), ("燃总", "然总"), ("染总", "然总"),
            ("冉部长", "然部长"), ("燃部长", "然部长"), ("燃不长", "然不长"),
            ("冉冉", "然然"), ("燃燃", "然然"),
            ("染比", "然比"), ("燃比", "然比"), ("冉比", "然比"), ("染笔", "然比"), ("燃笔", "然比"),
            ("耿天使", "梗天使"),
            ("佩拉", "贝拉"), ("被拉", "贝拉"), ("贝啦", "贝拉"), ("拉拉", "贝拉"), ("辣辣", "贝拉"),
            ("辣姐", "拉姐"),
            ("北极星", "贝极星"), ("贝吉星", "贝极星"), ("被极星", "贝极星"), ("贝奇星", "贝极星"), ("贝基星", "贝极星"), ("被吉星", "贝极星"), ("贝极极", "贝极星"),
            ("小林", "小琳"), ("小林得志", "小琳得志"), ("小林德志", "小琳得志"),
            ("乃琳坤", "乃琳困"), ("乃琳昆", "乃琳困"), ("奶离困", "乃琳困"), ("乃琳奎", "乃琳Queen"),
            ("奶王木木", "乃王木木"),
            ("奶琳", "乃琳"), ("乃林", "乃琳"), ("奶林", "乃琳"), ("奶玲", "乃琳"), ("奶灵", "乃琳"),
            ("奶麒麟", "奶淇琳"), ("乃麒麟", "奶淇琳"), ("奶淇淋", "奶淇琳"), ("奶昔林", "奶淇琳"), ("奶昔琳", "奶淇琳"), ("奶精灵", "奶淇琳"), ("乃精灵", "奶淇琳"), ("冰淇淋", "奶淇琳"),
            ("奶宝", "乃宝"), ("奈宝", "乃宝"), ("奶包", "乃宝"), ("奶比", "乃比"), ("奶姐", "乃姐"), ("林宝", "琳宝"),
            ("奶老师", "乃老师"), ("奈老师", "乃老师"), ("南老师", "乃老师"), ("男老师", "乃老师"), ("赖老师", "乃老师"),
            ("向往大魔王", "向晚大魔王"), ("王向往", "王向晚"), ("向往", "向晚"), ("像晚", "向晚"), ("笑晚", "向晚"),
            ("顶晚人", "顶碗人"), ("丁晚人", "顶碗人"), ("顶万人", "顶碗人"), ("丁万仁", "顶碗人"), ("顶王人", "顶碗人"),
            ("小婉", "小晚"), ("小碗", "小晚"), ("玩宝", "晚宝"), ("婉宝", "晚宝"),
            ("婉婉", "晚晚"), ("碗碗", "晚晚"), ("碗比", "晚比"), ("玩比", "晚比"), ("玩笔", "晚比"), ("婉比", "晚比"), ("完比", "晚比"),
            ("玩指导", "晚指导"), ("碗指导", "晚指导"), ("婉指导", "晚指导"), ("婉言婉语", "晚言晚语"),
            ("王力可乐", "王力口乐"), ("王丽可乐", "王力口乐"), ("皇家骑士", "皇珈骑士"),
            ("奶贝", "乃贝"), ("喜拉奶", "喜拉乃"), ("洗拉奶", "喜拉乃"), ("希拉奶", "喜拉乃"), ("西拉奶", "喜拉乃"), ("吸拉奶", "喜拉乃"), ("洗拉乃", "喜拉乃"), ("希拉乃", "喜拉乃"),
            ("加晚饭", "嘉晚饭"), ("加碗饭", "嘉晚饭"), ("家晚饭", "嘉晚饭"), ("果单皮", "果丹皮"), ("果蛋皮", "果丹皮"),
            ("心宜不是心宜", "心宜不是心仪"), ("心旷神怡", "心旷神宜"), ("今日已心动", "今日宜心动"), ("今日一心动", "今日宜心动"), ("沦陷信号", "沦陷讯号"),
            ("菲奥娜", "Fiona"), ("菲欧娜", "Fiona"), ("飞奥娜", "Fiona"),
            ("心仪", "心宜"), ("欣怡", "心宜"), ("心怡", "心宜"), ("心意", "心宜"),
            ("星球仪", "心球仪"), ("星球衣", "心球仪"), ("新球仪", "心球仪"), ("星球一", "心球仪"), ("心球一", "心球仪"),
            ("怡宝", "宜宝"), ("一宝", "宜宝"), ("仪宝", "宜宝"), ("易宝", "宜宝"), ("伊宝", "宜宝"), ("依宝", "宜宝"), ("已宝", "宜宝"),
            ("怡总", "宜总"), ("一总", "宜总"), ("怡姐", "宜姐"), ("小海报", "小海豹"), ("小海宝", "小海豹"),
            ("小姨", "小宜"), ("小仪", "小宜"), ("小怡", "小宜"), ("小一", "小宜"), ("小艺", "小宜"),
            ("格拉迪斯", "Gladys"), ("格拉蒂斯", "Gladys"), ("格拉迪丝", "Gladys"), ("格拉蒂丝", "Gladys"), ("galadis", "Gladys"),
            ("思诺思诺", "思诺snow"), ("爱妻日", "爱七日"),
            ("斯诺", "思诺"), ("诗诺", "思诺"), ("施诺", "思诺"),
            ("罗宝", "诺宝"), ("洛宝", "诺宝"), ("糯宝", "诺宝"),
            ("小海罗", "小海诺"), ("小海洛", "小海诺"), ("小孩诺", "小海诺"),
            ("小罗", "小螺"), ("小洛", "小诺"), ("小落", "小诺"),
            ("浙江娱乐", "枝江娱乐"), ("之江娱乐", "枝江娱乐"), ("支江娱乐", "枝江娱乐"), ("山药舞台", "闪耀舞台"),
            ("之江", "枝江"), ("知江", "枝江"), ("支江", "枝江"), ("这江", "枝江"),
            ("坨坨", "驼驼"), ("土坨", "驼驼"), ("坨子", "驼子"), ("托姐", "驼姐"), ("坨姐", "驼姐"), ("妥姐", "驼姐"), ("拖姐", "驼姐"),
            ("姐姐坨", "姐姐驼"), ("姐姐托", "姐姐驼"), ("企鹅坨", "企鹅驼"), ("企鹅托", "企鹅驼"), ("领导坨", "领导驼"), ("妈妈坨", "妈妈驼"), ("剪辑坨", "剪辑驼"), ("导演托", "导演驼"), ("导演坨", "导演驼"), ("坨老师", "驼老师"), ("托托老师", "驼驼老师"), ("枝江醋坨", "枝江醋驼"), ("阿曹", "阿草"),
            ("坤老师", "困老师"), ("坤坤", "困困"), ("林总", "琳总"), ("林姐", "琳姐"), ("玲姐", "琳姐"), ("奶一工作室", "乃一工作室"), ("伊总", "宜总"), ("易总", "宜总"), ("乙宝", "宜宝"),
            ("汉次方", "憨次方"), ("唐瓷碗", "糖瓷碗"), ("盛嘉然", "圣嘉然"), ("嘉仁", "嘉然"), ("碗宝", "晚宝"), ("碗总", "晚总"), ("完笔", "晚比"),
            ("枝江学员", "枝江学院"), ("浙江学员", "枝江学院"), ("浙江学院", "枝江学院"), ("浙江大楼", "枝江大楼"), ("浙江综艺", "枝江综艺"), ("浙江百科", "枝江百科"), ("山腰舞台", "闪耀舞台"),
            ("切片慢", "切片man"), ("切片漫", "切片man"), ("瑞评", "锐评"), ("难崩", "难绷"), ("崩不住", "绷不住"), ("蹦不住", "绷不住"), ("磕cp", "嗑cp"), ("言文字", "颜文字"), ("弹幕机", "弹幕姬"), ("同阶", "同接"), ("同街", "同接"), ("单波", "单播"), ("双波", "双播"), ("电台会", "电台回"), ("杂谈会", "杂谈回"), ("哥回", "歌回"), ("射牛", "社牛"), ("限充", "现充"), ("地域笑话", "地狱笑话"), ("桃园恋歌", "桃源恋歌"), ("季明月", "寄明月"), ("达拉崩巴", "达拉崩吧"),
            ("贝拉克拉", "贝拉kira"), ("贝拉kila", "贝拉kira"), ("贝拉killa", "贝拉kira"), ("贝拉quila", "贝拉kira"),
            ("贝拉k拉", "贝拉kira"), ("贝拉k啦", "贝拉kira"), ("贝拉t啦", "贝拉kira"), ("贝拉提拉", "贝拉kira"), ("贝拉基拉", "贝拉kira"),
            ("a索", "asoul"), ("asou", "asoul"), ("a色", "asoul"), ("aso", "asoul"), ("a兽", "asoul"), ("a首", "asoul"),
            ("明朝", "鸣潮"), ("明潮", "鸣潮"), ("名潮", "鸣潮"), ("艾米斯", "爱弥斯"), ("千笑", "千咲"), ("千孝", "千咲"), ("守暗人", "守岸人"), ("维丽奈", "维里奈"), ("战霜", "战双"), ("帕米什", "帕弥什"),
        ),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
)
_DEDUP_HOMOPHONE_LOOKUP = dict(_DEDUP_HOMOPHONE_MAP)
_DEDUP_HOMOPHONE_RE = re.compile(
    "|".join(re.escape(k) for k, _ in _DEDUP_HOMOPHONE_MAP),
    re.IGNORECASE,
)


def _count_domain_hotwords(text: str) -> int:
    if not text:
        return 0
    return len(_DOMAIN_HOTWORD_RE.findall(text))


def _homophone_dedup_key(text: str) -> str:
    norm = _norm_text(text)
    if not norm:
        return ""
    return _DEDUP_HOMOPHONE_RE.sub(
        lambda m: _DEDUP_HOMOPHONE_LOOKUP.get(m.group(0).lower(), m.group(0)),
        norm,
    )


@dataclass
class FusionStats:
    qwen_input: int = 0
    official_input: int = 0
    qwen_kept: int = 0
    official_gap_filled: int = 0
    official_singing_kept: int = 0
    official_music_dropped: int = 0
    singing_regions: int = 0
    speakers_inherited: int = 0
    speakers_unlabeled: int = 0
    speakers_ambiguous: int = 0
    qwen_hotword_protected: int = 0
    official_homophone_deduped: int = 0
    output_total: int = 0


def _cjk_lat_counts(text: str) -> Tuple[int, int]:
    return len(_CJK_RE.findall(text or "")), len(_LATIN_RE.findall(text or ""))


def _norm_text(text: str) -> str:
    return _NORM_RE.sub("", (text or "").lower())


def _interval_overlap(a_s: float, a_e: float, b_s: float, b_e: float) -> float:
    return max(0.0, min(a_e, b_e) - max(a_s, b_s))


def fuse_qwen3_and_official_subtitles(
    qwen_subs: Sequence[Dict[str, Any]],
    official_subs: Sequence[Dict[str, Any]],
    *,
    up_name: Optional[str] = None,
    pub_date: Optional[str] = None,
    scene_type: Optional[str] = None,
    speaker_donors: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], FusionStats]:
    """将同一分 P 的 Qwen3 字幕与 B 站官方字幕融合为单条高质量时间轴."""
    stats = FusionStats(qwen_input=len(qwen_subs), official_input=len(official_subs))

    q_list = sorted(
        [dict(x) for x in qwen_subs if str(x.get("content") or "").strip()],
        key=lambda x: (float(x["start_sec"]), float(x["end_sec"])),
    )
    o_list = sorted(
        [dict(x) for x in official_subs if str(x.get("content") or "").strip()],
        key=lambda x: (float(x["start_sec"]), float(x["end_sec"])),
    )

    if not q_list and not o_list:
        return [], stats
    if not q_list:
        out = [dict(x, source="bilibili_ai") for x in o_list]
        stats.official_gap_filled = len(out)
        stats.output_total = len(out)
        return out, stats
    if not o_list:
        out = [dict(x, source="asr_qwen3") for x in q_list]
        stats.qwen_kept = len(out)
        stats.output_total = len(out)
        return out, stats

    # 1. 对官方字幕中的 ♪ 音乐行按 <= 8s 且中间无连续口语插话聚类，区分“真实中文演唱”与“BGM 乱码幻觉”
    music_idxs = [i for i, s in enumerate(o_list) if "♪" in str(s.get("content") or "")]
    m_clusters: List[List[int]] = []
    for i in music_idxs:
        if m_clusters:
            prev_i = m_clusters[-1][-1]
            gap_sec = float(o_list[i]["start_sec"]) - float(o_list[prev_i]["end_sec"])
            # 若两条 ♪ 之间存在 >= 2 条非音乐口语插话且总时长 >= 5s，或间隔 > 8s，拆开避免吞掉歌间聊天
            interlude_lines = [
                o_list[k]
                for k in range(prev_i + 1, i)
                if "♪" not in str(o_list[k].get("content") or "")
            ]
            interlude_dur = sum(
                max(0.0, float(x["end_sec"]) - float(x["start_sec"])) for x in interlude_lines
            )
            if gap_sec <= 8.0 and not (len(interlude_lines) >= 2 and interlude_dur >= 5.0):
                m_clusters[-1].append(i)
                continue
        m_clusters.append([i])

    valid_music_idx: set[int] = set()
    singing_regions: List[Tuple[float, float]] = []

    for cl in m_clusters:
        txt = " ".join(str(o_list[i]["content"]).replace("♪", "").strip() for i in cl)
        cjk, lat = _cjk_lat_counts(txt)
        total = cjk + lat
        cjk_ratio = (cjk / total) if total > 0 else 0.0
        s0 = float(o_list[cl[0]]["start_sec"])
        e0 = float(o_list[cl[-1]]["end_sec"])

        q_in = [q for q in q_list if float(q["end_sec"]) > s0 and float(q["start_sec"]) < e0]
        q_cjk = sum(_cjk_lat_counts(str(q["content"]))[0] for q in q_in)

        is_valid_zh_music = (cjk >= 6 and cjk_ratio >= 0.72) or (
            len(cl) >= 2 and cjk >= 10 and cjk_ratio >= 0.65
        )
        # 仅当官方演唱歌词覆盖明显优于 Qwen3 时才由官方接管该演唱区，避免歌回里 Qwen3 识别更全反被降级
        override_q = (
            is_valid_zh_music
            and len(cl) >= 3
            and cjk >= 25
            and (cjk >= q_cjk * 1.15 or (q_cjk < 40 and cjk >= 60))
        )

        if is_valid_zh_music:
            for i in cl:
                lc, ll = _cjk_lat_counts(str(o_list[i]["content"]))
                if lc >= 2 or (lc >= 1 and ll == 0):
                    valid_music_idx.add(i)
                else:
                    stats.official_music_dropped += 1
        else:
            stats.official_music_dropped += len(cl)

        if override_q:
            singing_regions.append((s0, e0))

    stats.singing_regions = len(singing_regions)

    def _in_singing_region(s: float, e: float) -> bool:
        mid = 0.5 * (s + e)
        dur = max(0.01, e - s)
        for rs, re_ in singing_regions:
            if rs <= mid <= re_:
                return True
            if _interval_overlap(s, e, rs, re_) / dur >= 0.5:
                return True
        return False

    # 2. 主轨：保留所有常规口语 Qwen3 字幕；
    #    即使落在官方中文演唱覆盖区内，也做逐句精判：
    #      - 若该句实际未被官方有效 ♪ 行覆盖（歌间短插话），保留 Qwen3；
    #      - 若 Qwen3 识别出的枝江专有名词热词数严格多于重叠官方 ♪ 行（防官方错词覆盖 Qwen3 正确结果），保留 Qwen3！
    valid_singing_music: List[Tuple[float, float, int]] = []
    for i in sorted(valid_music_idx):
        os_i, oe_i = float(o_list[i]["start_sec"]), float(o_list[i]["end_sec"])
        if _in_singing_region(os_i, oe_i):
            cleaned_o = clean_subtitle_text(
                str(o_list[i].get("content") or ""),
                up_name=up_name,
                pub_date=pub_date,
            )
            valid_singing_music.append((os_i, oe_i, _count_domain_hotwords(cleaned_o)))

    kept_q: List[Dict[str, Any]] = []
    for q in q_list:
        qs, qe = float(q["start_sec"]), float(q["end_sec"])
        if _in_singing_region(qs, qe):
            q_dur = max(0.05, qe - qs)
            ov_music = [
                (ms, me, m_hot)
                for ms, me, m_hot in valid_singing_music
                if me > qs and ms < qe
            ]
            music_ov = sum(_interval_overlap(qs, qe, ms, me) for ms, me, _ in ov_music)
            if (music_ov / q_dur) < 0.25:
                # 歌间插话未被官方 ♪ 行覆盖：保留 Qwen3 更高精度口语
                pass
            else:
                q_cleaned = clean_subtitle_text(
                    str(q.get("content") or ""),
                    up_name=up_name,
                    pub_date=pub_date,
                )
                q_hot = _count_domain_hotwords(q_cleaned)
                m_hot_total = sum(m_hot for _, _, m_hot in ov_music)
                if q_hot > m_hot_total:
                    # Qwen3 命中了官方未识出的专有名词热词：绝不被官方错词覆盖
                    stats.qwen_hotword_protected += 1
                else:
                    continue
        item = dict(q)
        item["source"] = FUSED_SUBTITLE_SOURCE
        item["_origin"] = "qwen3"
        kept_q.append(item)
    stats.qwen_kept = len(kept_q)

    # 预建 Qwen3 索引（bisect 加速），确保 4~6 小时超长团播也能毫秒级完成融合
    q_starts = [float(q["start_sec"]) for q in kept_q]
    q_max_dur = max((max(0.0, float(q["end_sec"]) - float(q["start_sec"])) for q in kept_q), default=0.0)

    def _query_q_window(win_s: float, win_e: float) -> List[Dict[str, Any]]:
        if not kept_q:
            return []
        lo = bisect.bisect_left(q_starts, win_s - q_max_dur)
        hi = bisect.bisect_right(q_starts, win_e)
        return [
            kept_q[k]
            for k in range(lo, hi)
            if float(kept_q[k]["end_sec"]) >= win_s and float(kept_q[k]["start_sec"]) <= win_e
        ]

    # 3. 补齐层：
    #    - 在官方中文演唱覆盖区内：采用官方有效演唱/歌词行（但不覆盖已被热词/插话护栏保留的 Qwen3 行）；
    #    - 非音乐行（含歌间插话与普通口语区）：统一做时间重叠 + 文本/同音去重，严防官方错词重复污染 Qwen3 主轨。
    rescued_o: List[Dict[str, Any]] = []
    for idx, o in enumerate(o_list):
        os_, oe = float(o["start_sec"]), float(o["end_sec"])
        content = str(o.get("content") or "")
        is_music = "♪" in content

        if is_music:
            if idx not in valid_music_idx:
                continue
            ov_q = _query_q_window(os_, oe)
            ov = sum(_interval_overlap(os_, oe, float(q["start_sec"]), float(q["end_sec"])) for q in ov_q)
            dur = max(0.05, oe - os_)
            if _in_singing_region(os_, oe):
                # 若该时间段已被受保护的 Qwen3 正确热词/插话行覆盖，则跳过劣质官方 ♪ 行
                if (ov / dur) >= 0.30 or ov >= 0.65:
                    continue
                item = dict(o)
                item["source"] = FUSED_SUBTITLE_SOURCE
                item["_origin"] = "official_singing"
                rescued_o.append(item)
                stats.official_singing_kept += 1
                continue
            # 演唱覆盖区之外的零星有效中文 ♪ 行：仅在 Qwen3 完全无覆盖时补入
            if ov / dur < 0.15:
                item = dict(o)
                item["source"] = FUSED_SUBTITLE_SOURCE
                item["_origin"] = "official_singing"
                rescued_o.append(item)
                stats.official_singing_kept += 1
            continue

        # 非音乐口语行（无论是否在演唱区内，均严格尊重已保留的 Qwen3 主轨，绝不覆盖 Qwen3 口语）
        dur = max(0.05, oe - os_)
        nearby_q = _query_q_window(os_ - 2.5, oe + 2.5)
        ov = sum(_interval_overlap(os_, oe, float(q["start_sec"]), float(q["end_sec"])) for q in nearby_q)
        if (ov / dur) >= 0.30 or ov >= 0.65:
            continue

        o_norm = _norm_text(content)
        if not o_norm:
            continue
        o_canon = _homophone_dedup_key(content)

        is_dup = False
        is_homophone_dup = False
        if nearby_q:
            combined_q_norm = "".join(_norm_text(str(q["content"])) for q in nearby_q)
            combined_q_canon = "".join(_homophone_dedup_key(str(q["content"])) for q in nearby_q)
            if len(o_norm) >= 3 and o_norm in combined_q_norm:
                is_dup = True
            elif len(o_canon) >= 3 and o_canon in combined_q_canon:
                is_dup = True
                is_homophone_dup = True
            else:
                for q in nearby_q:
                    qn = _norm_text(str(q["content"]))
                    if not qn:
                        continue
                    # 子串包含或高相似度视为重复句
                    if len(o_norm) >= 4 and (o_norm in qn or qn in o_norm):
                        is_dup = True
                        break
                    if difflib.SequenceMatcher(None, o_norm, qn).ratio() >= 0.58:
                        is_dup = True
                        break
                    # 同音热词折叠后去重（防“家人跑了”与“嘉然跑了”、“假心它能飞”与“嘉心糖能飞”因时间略偏而并存）
                    qc = _homophone_dedup_key(str(q["content"]))
                    if qc and (
                        (len(o_canon) >= 4 and (o_canon in qc or qc in o_canon))
                        or difflib.SequenceMatcher(None, o_canon, qc).ratio() >= 0.65
                    ):
                        is_dup = True
                        is_homophone_dup = True
                        break
        if is_dup:
            if is_homophone_dup:
                stats.official_homophone_deduped += 1
            continue

        # 轻微裁剪边界，防止与紧邻 Qwen3 行重叠
        adj_s, adj_e = os_, oe
        for q in nearby_q:
            qs, qe = float(q["start_sec"]), float(q["end_sec"])
            if qs <= adj_s < qe:
                adj_s = qe
            if qs < adj_e <= qe:
                adj_e = qs
        if adj_e < adj_s:
            adj_s, adj_e = os_, oe

        item = dict(o)
        item["start_sec"] = adj_s
        item["end_sec"] = adj_e
        item["source"] = FUSED_SUBTITLE_SOURCE
        item["_origin"] = "official_singing" if _in_singing_region(os_, oe) else "official_gap"
        rescued_o.append(item)
        if _in_singing_region(os_, oe):
            stats.official_singing_kept += 1
        else:
            stats.official_gap_filled += 1

    # 4. 合并清洗、标准化与去重
    merged = kept_q + rescued_o
    merged.sort(key=lambda x: (float(x["start_sec"]), float(x["end_sec"])))

    # 5. 从已有声纹标注的源轨按时间重叠投影继承 speaker_name / speaker_conf，避免单播场次重复跑声纹
    donors = sorted(
        [
            (
                float(d["start_sec"]),
                float(d["end_sec"]),
                str(d.get("speaker_name") or "").strip(),
                float(d.get("speaker_conf") or 0.0),
            )
            for d in (*q_list, *o_list, *(speaker_donors or ()))
            if str(d.get("speaker_name") or "").strip()
        ],
        key=lambda x: (x[0], x[1]),
    )
    d_starts = [d[0] for d in donors]
    d_max_dur = max((max(0.0, d[1] - d[0]) for d in donors), default=0.0)
    solo_members = {"嘉然", "贝拉", "乃琳", "向晚", "心宜", "思诺"}
    eff_scene = str(scene_type or "").strip().lower()
    solo_fallback_spk = str(up_name or "").strip() if (eff_scene == "solo" and str(up_name or "").strip() in solo_members) else ""

    final_rows: List[Dict[str, Any]] = []
    seen: set[Tuple[float, float, str]] = set()
    for item in merged:
        text = clean_subtitle_text(
            str(item.get("content") or ""),
            up_name=up_name,
            pub_date=pub_date,
        )
        if is_noise_line(text):
            continue
        s_sec, e_sec = normalize_timestamp(item.get("start_sec", 0.0), item.get("end_sec", 0.0))
        key = (s_sec, e_sec, text)
        if key in seen:
            continue
        seen.add(key)

        spk = str(item.get("speaker_name") or "").strip()
        conf = float(item.get("speaker_conf") or 0.0)
        if not spk and donors:
            lo = bisect.bisect_left(d_starts, s_sec - d_max_dur - 1.5)
            hi = bisect.bisect_right(d_starts, e_sec + 1.5)
            ov_by_spk: Dict[str, Tuple[float, float]] = {}
            nearest_spk = ""
            nearest_conf = 0.0
            nearest_dist = 1.51
            for k in range(lo, hi):
                ds, de, dspk, dconf = donors[k]
                ov = _interval_overlap(s_sec, e_sec, ds, de)
                if ov > 0.0:
                    prev_ov, prev_c = ov_by_spk.get(dspk, (0.0, 0.0))
                    ov_by_spk[dspk] = (prev_ov + ov, max(prev_c, dconf))
                else:
                    dist = min(abs(s_sec - de), abs(ds - e_sec))
                    if dist < nearest_dist:
                        nearest_dist = dist
                        nearest_spk = dspk
                        nearest_conf = dconf
            if ov_by_spk:
                if len(ov_by_spk) >= 2:
                    stats.speakers_ambiguous += 1
                best_spk, (_, best_c) = max(ov_by_spk.items(), key=lambda kv: (kv[1][0], kv[1][1]))
                spk = best_spk
                conf = round(best_c, 4)
                stats.speakers_inherited += 1
            elif nearest_spk:
                spk = nearest_spk
                conf = round(nearest_conf * 0.9, 4)
                stats.speakers_inherited += 1
            elif solo_fallback_spk:
                spk = solo_fallback_spk
                conf = 0.65
                stats.speakers_inherited += 1

        if not spk:
            stats.speakers_unlabeled += 1

        final_rows.append(
            {
                "start_sec": s_sec,
                "end_sec": e_sec,
                "content": text,
                "speaker_name": spk,
                "speaker_conf": conf,
                "source": FUSED_SUBTITLE_SOURCE,
            }
        )

    stats.output_total = len(final_rows)
    return final_rows, stats
