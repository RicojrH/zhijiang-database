"""单场直播时间轴大纲与分时段话题关键词提取（零外部依赖，纯标准库实现）."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 句内硬切分符：标点、空白、常见语气助词与人称/指示代词
_HARD_SPLIT_RE = re.compile(
    r"[^\u4e00-\u9fffA-Za-z0-9]+"
    r"|[的了呢啊吧呀嘛哦噢嗯诶哎唉哇啦咯呗吗么哈嘿喂呜呐咧哒嘻哼呸呃呵]"
    r"|[我你您他她它咱俺们这那哪谁啥某]"
)

_EN_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{1,15}\b")
_ZH_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

# 口语高频连接词/副词/虚词（作为短语边界先切掉，避免拼出伪词）
_SPOKEN_GLUE_RE = re.compile(
    r"不是|没有|不要|不能|不会|不知道|不可能|差不多|为什么|怎么样|怎么办|什么时候|不好意思|对不起|没关系"
    r"|就是|然后|但是|因为|所以|如果|虽然|不过|其实|感觉|觉得|知道|可以|应该|已经|还是|或者"
    r"|真的|非常|特别|比较|一点|一下|一个|什么|怎么|这样|那样|现在|时候|大家|东西|事情|问题"
    r"|喜欢|感谢|谢谢|欢迎|拜拜|好像|可能|反正|确实|肯定|完全|直接|一直|一起|一般|一样|有点"
    r"|有些|很多|好多|超级|刚才|之前|之后|以后|以前|开始|结束|出来|进来|上去|下来|起来|过来"
    r"|过去|回去|回来|看到|听到|说到|以为|希望|需要|准备|看看|听听|说说|聊聊|辛苦|晚安|你好"
    r"|里面|外面|上面|下面|旁边|前面|后面|这里|那里|哪里|自己|别人|今天|昨天|明天|今年|去年"
    r"|明年|每天|每次|一会|一些|一种|一切|一定|以及|而且|并且|不仅|只要|只有|除非|即使|哪怕"
    r"|无论|不管|关于|对于|至于|除了|居然|竟然|果然|当然|本来|原来|突然|忽然|终于|差点|几乎"
    r"|大概|也许|或许|必须|千万|干嘛|为啥|咋办|挺好|真好|还好|不好|不行|居然|竟然|这么|那么"
    r"|有点儿|一下子|一会儿|等一下|看一看|听一听|试一试|讲一讲|聊一聊|说一说|谢谢大家|大家好"
)

# 候选词首尾不宜出现的弱功能字（过滤截断碎片，如"在唱""吃着""太棒"）
_EDGE_WEAK_CHARS = frozenset(
    "是在有和与跟给把被让向往从对到为于就都也还又再才很太更最真挺蛮不没别要会能可得着过"
    "个些种次句遍场只条块儿超较既却虽然而且则若如像似乎曾刚终竟仍并去来上下开做干搞弄"
    "拿放看听说讲问叫吃喝玩太好大少多高长短快慢先后正总常老每各全半几两三四五六七八九十"
    "零一首边人天何佛出近请应外"
)

# 4字候选词内部也不宜夹杂硬虚词（如"拉是在冷""天就要出"）
_INNER_FUNCTION_CHARS = frozenset("是在有和就都也还又再不没要会能可得着过零")

# 常见英文与口语停用词
_STOPWORDS = frozenset(
    {
        "ok", "okay", "yes", "no", "oh", "ah", "um", "uh", "ha", "haha", "wow", "hey",
        "hi", "hello", "bye", "good", "nice", "well", "just", "like", "the", "and", "for",
        "that", "this", "with", "from", "have", "what", "when", "where", "they", "them",
        "you", "your", "are", "was", "were", "not", "but", "all", "can", "will", "one",
        "two", "three", "out", "get", "got", "let", "see", "now", "how", "why", "who",
        "he", "she", "it", "is", "in", "on", "to", "of", "so", "my", "we", "me", "up",
        "do", "go", "be", "by", "at", "as", "or", "if", "ya", "la", "da", "na", "sorry",
        "thank", "thanks", "please", "yeah", "yep", "nope", "very", "much", "too", "here",
        "哈哈", "哈哈哈", "哈哈哈哈", "对对", "好好", "行行", "嗯嗯", "啊啊", "哦哦",
        "等等", "等等等", "是的", "对的", "好的", "行的", "可以", "不错", "厉害", "可爱",
        "开心", "快乐", "加油", "辛苦", "谢谢", "感谢", "欢迎", "拜拜", "再见", "晚安",
        "早安", "午安", "大家", "各位", "宝宝", "宝贝", "家人", "朋友", "老板", "兄弟",
        "姐妹", "老师", "同学", "东西", "事情", "地方", "时间", "时候", "问题", "意思",
        "感觉", "觉得", "知道", "以为", "发现", "看到", "听到", "想到", "记得", "忘记",
        "出来", "进去", "上去", "下去", "起来", "过来", "过去", "回来", "回去", "一下",
        "一点", "一些", "一个", "一样", "一直", "一起", "一定", "一般", "一会", "今天",
        "昨天", "明天", "现在", "刚才", "以前", "以后", "之前", "之后", "最近", "每次",
        "每天", "晚上", "早上", "中午", "下午", "小时", "分钟", "秒钟", "不行",
        "不好", "不能", "不会", "不要", "不是", "没有", "没事", "没关系", "怎么", "什么",
        "为什么", "怎么样", "哪里", "这里", "那里", "自己", "别人", "人家", "其实", "反正",
        "确实", "肯定", "应该", "可能", "好像", "特别", "非常", "超级", "真的",
        "比较", "完全", "直接", "突然", "终于", "差点", "几乎", "大概", "也许", "或许",
        "当然", "本来", "原来", "居然", "竟然", "果然", "就是", "然后", "但是", "因为",
        "所以", "如果", "虽然", "不过", "还是", "或者", "而且", "并且", "只要", "只有",
        "无论", "不管", "关于", "对于", "除了", "呵呵", "嘻嘻", "嘿嘿", "呜呜",
        "哎呀", "天呐", "天哪", "卧槽", "救命", "离谱", "无语", "搞笑", "好玩", "好看",
        "好听", "好吃", "好喝", "好累", "好困", "好饿", "好热", "好冷", "好难", "好惨",
        "好烦", "好笑", "好爽", "好强", "好绝", "绝了", "笑了", "崩了", "麻了", "寄了",
        "完了", "好了", "来了", "去了", "走了", "到了", "懂了", "明白了", "知道了", "没了",
        "太棒", "真棒", "冲呀", "冲啊", "可以的", "没问题", "太难", "太累", "当时", "适合",
        "直播间", "弹幕", "美丽", "漂亮", "愿意", "单纯",
    }
)


def format_bucket_hms(sec: float) -> str:
    """将秒数格式化为紧凑时间戳 HH:MM 或 MM:SS（大纲导航用）."""
    total = max(0, int(round(float(sec))))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _extract_line_terms(text: str) -> List[str]:
    """从单条字幕中提取高质量中英文候选话题词（2~4字中文短语 + 英文词）."""
    if not text:
        return []
    terms: List[str] = []

    # 1. 英文/混合缩写词（如 ASOUL / BGM / LOL / VR / MC 等）
    for m in _EN_TOKEN_RE.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        if low in _STOPWORDS or len(low) < 2 or low.isdigit():
            continue
        terms.append(tok.upper() if len(tok) <= 4 else tok)

    # 2. 中文短语切分与清洗
    cleaned = _SPOKEN_GLUE_RE.sub(" ", text)
    for seg in _HARD_SPLIT_RE.split(cleaned):
        for run in _ZH_RUN_RE.findall(seg):
            n = len(run)
            if n < 2:
                continue
            # 2~4 字完整短块优先作为候选；超长块抽取 2~4 字词（受首尾与内部虚词约束）
            if 2 <= n <= 4:
                if _is_valid_zh_term(run):
                    terms.append(run)
            max_k = min(4, n)
            for k in range(2, max_k + 1):
                if k == n and n <= 4:
                    continue
                for i in range(0, n - k + 1):
                    cand = run[i : i + k]
                    if _is_valid_zh_term(cand):
                        terms.append(cand)
    return terms


def _is_valid_zh_term(term: str) -> bool:
    if len(term) < 2 or len(term) > 4:
        return False
    if term in _STOPWORDS:
        return False
    if term[0] in _EDGE_WEAK_CHARS or term[-1] in _EDGE_WEAK_CHARS:
        return False
    if len(term) >= 3 and any(ch in _INNER_FUNCTION_CHARS for ch in term[1:-1]):
        return False
    # 排除叠字噪音（如"啊啊""哈哈"等纯单字重复）
    if len(set(term)) == 1:
        return False
    return True


def _consolidate_bucket_terms(
    counts: Counter[str],
    min_tf: int,
) -> Dict[str, float]:
    """同一时间桶内合并被长词完全覆盖的短子串（如'麦当劳'覆盖'麦当'/'当劳'）."""
    qualified = {t: c for t, c in counts.items() if c >= min_tf}
    if not qualified:
        return {}

    # 按长度降序检查：若长词在桶内频次 >= 短子串频次的 55%，则认为短子串主要是长词的碎片
    suppressed: set[str] = set()
    by_len_desc = sorted(qualified.keys(), key=lambda x: (-len(x), -qualified[x]))
    for longer in by_len_desc:
        if len(longer) < 3 or longer in suppressed:
            continue
        long_cnt = qualified[longer]
        for k in range(2, len(longer)):
            for i in range(0, len(longer) - k + 1):
                sub = longer[i : i + k]
                if sub in qualified and long_cnt >= qualified[sub] * 0.55:
                    suppressed.add(sub)

    out: Dict[str, float] = {}
    for term, cnt in qualified.items():
        if term in suppressed:
            continue
        # 适度偏好 3~4 字完整专名/短语，但避免长噪声压过高频 2 字实词
        len_bonus = 1.0 if len(term) == 2 else (1.22 if len(term) == 3 else 1.32)
        out[term] = float(cnt) * len_bonus
    return out


def build_part_segments(
    rows: Sequence[Dict[str, Any]],
    *,
    duration_sec: float = 0.0,
    bucket_sec: int = 600,
    top_k: int = 4,
    host_name: str = "",
) -> List[Dict[str, Any]]:
    """将一个分 P 的有序字幕切分为等长时间段，并计算每段的话题关键词与主要发言人."""
    if not rows:
        return []

    eff_bucket = max(180, min(1800, int(bucket_sec)))
    max_row_end = max(float(r.get("end_sec") or r.get("start_sec") or 0.0) for r in rows)
    total_dur = max(float(duration_sec or 0.0), max_row_end)

    buckets_lines: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        st = max(0.0, float(r.get("start_sec") or 0.0))
        b_idx = int(st // eff_bucket)
        buckets_lines[b_idx].append(r)

    sorted_indices = sorted(buckets_lines.keys())
    num_buckets = len(sorted_indices)

    # 第一遍：每个桶抽候选词并做桶内子串合并
    bucket_term_weights: Dict[int, Dict[str, float]] = {}
    bucket_raw_counts: Dict[int, Counter[str]] = {}
    doc_freq: Counter[str] = Counter()

    host_clean = str(host_name or "").strip()

    for b_idx in sorted_indices:
        lines = buckets_lines[b_idx]
        c: Counter[str] = Counter()
        for r in lines:
            # 单条字幕内对同一词去重，避免主播一句口癖连说 5 遍直接霸榜
            seen_in_line = set(_extract_line_terms(str(r.get("content") or "")))
            for term in seen_in_line:
                c[term] += 1
        bucket_raw_counts[b_idx] = c
        min_tf = 2 if len(lines) >= 12 else 1
        weights = _consolidate_bucket_terms(c, min_tf=min_tf)
        bucket_term_weights[b_idx] = weights
        for term in weights:
            doc_freq[term] += 1

    # 第二遍：按场内 TF-IDF 打分，抽出每段最具区分度的 top_k 话题词
    segments: List[Dict[str, Any]] = []
    for b_idx in sorted_indices:
        lines = buckets_lines[b_idx]
        seg_start = float(b_idx * eff_bucket)
        seg_end = float((b_idx + 1) * eff_bucket)
        if total_dur > 0 and seg_end > total_dur:
            seg_end = total_dur
        if seg_end <= seg_start:
            seg_end = float(lines[-1].get("end_sec") or seg_start + 1.0)

        weights = bucket_term_weights[b_idx]
        raw_c = bucket_raw_counts[b_idx]
        scored: List[Tuple[float, str]] = []
        for term, tf_w in weights.items():
            df = doc_freq[term]
            # 多段直播中，若几乎每段都出现（> 75% 桶），视为常驻口头禅降权
            idf = math.log((num_buckets + 1.5) / (df + 0.5)) + 0.35
            if num_buckets >= 4 and df >= num_buckets * 0.75:
                idf *= 0.45
            # 直播间本尊名字通常不算特殊话题，轻微降权（保留嘉宾/被提及成员）
            if host_clean and term == host_clean:
                idf *= 0.35
            score = (1.0 + math.log(max(1.0, tf_w))) * tf_w * idf
            scored.append((score, term))

        scored.sort(key=lambda x: (-x[0], -raw_c.get(x[1], 0), -len(x[1]), x[1]))

        picked: List[str] = []
        for _, cand in scored:
            if len(picked) >= top_k:
                break
            # 防止同段挑出互为子串或高度重叠的词（如"演唱会"+"唱会"、"小作文"+"作文"）
            if any(
                cand in prev
                or prev in cand
                or (len(cand) >= 2 and len(prev) >= 2 and len(set(cand) & set(prev)) >= 2)
                for prev in picked
            ):
                continue
            picked.append(cand)

        # 统计本段主要发言人（排除空与 其他/原声）
        sp_counter: Counter[str] = Counter()
        for r in lines:
            sp = str(r.get("speaker_name") or "").strip()
            if not sp or sp == "其他/原声":
                continue
            for one in sp.split("+"):
                one = one.strip()
                if one and one != "其他/原声":
                    sp_counter[one] += 1
        top_speakers = [name for name, _ in sp_counter.most_common(3)]

        first_start = float(lines[0].get("start_sec") or seg_start)
        segments.append(
            {
                "start_sec": int(seg_start),
                "end_sec": int(math.ceil(seg_end)),
                "first_line_sec": round(first_start, 2),
                "start_hms": format_bucket_hms(seg_start),
                "end_hms": format_bucket_hms(seg_end),
                "line_count": len(lines),
                "keywords": picked,
                "top_speakers": top_speakers,
            }
        )

    return segments
