"""枝江成员原创曲歌词自动纠错引擎（基于拼音模糊对齐 + 演唱簇语境确认）.

设计目标：
  1. 只在确认「确实在唱某首枝江原创曲」的局部时间簇内触发纠错（绝不误伤日常杂谈）；
  2. 基于无声调 + 模糊音拼音（z/zh、c/ch、s/sh、n/l、in/ing、en/eng、an/ang 等）做字符级对齐；
  3. 原生支持跨行切分漂移（如「踢踏风吹散烦恼的沙」同时匹配上一句句尾和下一句）、
     半句歌词、多句合并、带或不带 `♪` 包裹的字幕；
  4. 保留原字幕的 `♪` 装饰符与未匹配的前后口播插话；
  5. 既可用于存量数据库批量修复（FTS5 快速定位候选分 P），也可接入入库管道实时纠错。
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from pypinyin import Style, lazy_pinyin

from .db import CorpusDB
from .lyrics_library import DEFAULT_LYRICS_PATH, load_lyrics_library
from .tokenizer import build_fts_query, tokenize_for_fts

ProgressCallback = Callable[[str], None]

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_NOTE_WRAP_RE = re.compile(r"^\s*([♪♫♬♩]+\s*)(.*?)(\s*[♪♫♬♩]+)?\s*$")
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:['’][A-Za-z]+)*")
_PUNCT_STRIP_RE = re.compile(r"[\s,，.。!！?？、;；:：'\"“”‘’()（）\[\]【】《》~～…—·♪♫♬♩\-_/+]+")
_EN_WORD_RE = re.compile(r"[A-Za-z]+")


def _fuzzy_pinyin_unit(py: str) -> str:
    """将单个汉字的无声调拼音折叠为容错模糊音键，降低 ASR 常见近音误识差异."""
    s = (py or "").lower().strip()
    if not s:
        return ""
    # 平翘舌
    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]
    # 鼻边音 & f/h
    if s.startswith("l") and len(s) > 1:
        s = "n" + s[1:]
    if s.startswith("r") and len(s) > 1:
        s = "l" + s[1:]
    # 前后鼻音 & 常见韵母混淆
    for src, dst in (
        ("iang", "ian"),
        ("uang", "uan"),
        ("iong", "ion"),
        ("eng", "en"),
        ("ing", "in"),
        ("ang", "an"),
    ):
        if s.endswith(src):
            s = s[: -len(src)] + dst
            break
    # ui/un/iu 等简写已由 pypinyin 统一；e/o 常见口音混淆不强折叠以免误匹配
    if s == "ve":
        s = "ue"
    return s


def _split_char_units(text: str) -> List[Tuple[str, int, int]]:
    """提取文本中的匹配单元（单个汉字或完整英文/数字词），保留在原串中的起止下标."""
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text or "")]


_CHAR_FUZZY_CACHE: Dict[str, str] = {}


def _char_fuzzy_key(ch: str) -> str:
    k = _CHAR_FUZZY_CACHE.get(ch)
    if k is not None:
        return k
    py = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
    k = _fuzzy_pinyin_unit(py[0] if py else ch)
    _CHAR_FUZZY_CACHE[ch] = k
    return k


def _units_to_fuzzy_keys(units: Sequence[str], *, fast: bool = False) -> List[str]:
    """将字符/词单元列表转为一一对应的模糊拼音/小写英文键列表.

    fast=True 时使用单字缓存查表（用于全库粗筛提速 50 倍以上）；
    fast=False 时调用上下文感知的 lazy_pinyin（用于精确对齐纠错）。
    """
    if not units:
        return []
    if fast:
        return [
            _char_fuzzy_key(u) if (len(u) == 1 and _CJK_RE.match(u)) else f"en:{u.lower()}"
            for u in units
        ]
    # 只对汉字跑 pypinyin，英文/数字直接转小写并加 en: 前缀
    cjk_indices: List[int] = []
    cjk_chars: List[str] = []
    out: List[str] = [""] * len(units)
    for i, u in enumerate(units):
        if len(u) == 1 and _CJK_RE.match(u):
            cjk_indices.append(i)
            cjk_chars.append(u)
        else:
            out[i] = f"en:{u.lower()}"
    if cjk_chars:
        pys = lazy_pinyin("".join(cjk_chars), style=Style.NORMAL, errors="ignore")
        if len(pys) == len(cjk_chars):
            for idx, py in zip(cjk_indices, pys):
                out[idx] = _fuzzy_pinyin_unit(py)
        else:
            for idx, ch in zip(cjk_indices, cjk_chars):
                out[idx] = _char_fuzzy_key(ch)
    return out


def _norm_compare(text: str) -> str:
    return _PUNCT_STRIP_RE.sub("", (text or "").lower())


def _is_cjk_char(u: str) -> bool:
    return len(u) == 1 and bool(_CJK_RE.match(u))


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    """轻量编辑距离（用于短单元序列精确相似度打分）."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ai = a[i - 1]
        curr = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def _key_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    denom = max(len(a), len(b))
    if denom == 0:
        return 0.0
    return 1.0 - (_levenshtein(a, b) / denom)


def _exact_unit_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    la = [x.lower() for x in a]
    lb = [x.lower() for x in b]
    denom = max(len(la), len(lb))
    if denom == 0:
        return 0.0
    return 1.0 - (_levenshtein(la, lb) / denom)


def _char_edit_sim(a: str, b: str) -> float:
    na, nb = _norm_compare(a), _norm_compare(b)
    if not na or not nb:
        return 0.0
    return 1.0 - (_levenshtein(list(na), list(nb)) / max(len(na), len(nb)))


_PAIR_COST_CACHE: Dict[Tuple[str, str], float] = {}


def _fuzzy_key_edit_distance(ka: str, kb: str) -> float:
    """单单元替换代价：完全相同 0.0；近音（如 zhan/zhai）或同声母 0.55；完全不同 1.0."""
    if ka == kb:
        return 0.0
    if not ka or not kb:
        return 1.0
    pair = (ka, kb) if ka <= kb else (kb, ka)
    cached = _PAIR_COST_CACHE.get(pair)
    if cached is not None:
        return cached
    # 英文单词差异直接按字符比例计
    if ka.startswith("en:") and kb.startswith("en:"):
        ea, eb = ka[3:], kb[3:]
        cost = 1.0 - (1.0 - (_levenshtein(list(ea), list(eb)) / max(len(ea), len(eb))))
    elif ka.startswith("en:") or kb.startswith("en:"):
        # 常见中英混排音译（如 一抹 <-> Emo）降低误报但不强硬吞字
        cost = 0.85
    elif len(ka) >= 2 and len(kb) >= 2:
        # 声母/韵母高度相似的常见 ASR 错音（如 踹/拽、库/快、血/雪、满/万、考/烤）
        if ka[0] == kb[0] or ka[-2:] == kb[-2:]:
            cost = 0.55
        elif abs(len(ka) - len(kb)) <= 1 and _levenshtein(list(ka), list(kb)) == 1:
            cost = 0.45
        else:
            cost = 1.0
    else:
        cost = 1.0
    if len(_PAIR_COST_CACHE) < 65536:
        _PAIR_COST_CACHE[pair] = cost
    return cost


def _weighted_key_similarity(
    a: Sequence[str], b: Sequence[str], *, min_sim: float = 0.0
) -> float:
    """加权模糊拼音序列相似度（支持近音替换更低的代价 + 下界早停）."""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    denom = float(max(la, lb))
    max_cost = (1.0 - min_sim) * denom if min_sim > 0.0 else denom + 1.0
    prev = [float(j) for j in range(lb + 1)]
    cost_fn = _fuzzy_key_edit_distance
    for i in range(1, la + 1):
        ai = a[i - 1]
        curr = [float(i)] + [0.0] * lb
        row_min = curr[0]
        for j in range(1, lb + 1):
            sub_cost = cost_fn(ai, b[j - 1])
            v = prev[j] + 0.9
            v2 = curr[j - 1] + 0.9
            if v2 < v:
                v = v2
            v3 = prev[j - 1] + sub_cost
            if v3 < v:
                v = v3
            curr[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_cost:
            return 0.0
        prev = curr
    return max(0.0, 1.0 - (prev[lb] / denom))


@dataclass
class CompiledSong:
    title: str
    song_type: str
    singers: Tuple[str, ...]
    lines: Tuple[str, ...]
    # 拼接后的歌词文本与单元流（用于跨行切分漂移匹配）
    joined_text: str
    stream_units: Tuple[str, ...]
    stream_keys: Tuple[str, ...]
    stream_char_spans: Tuple[Tuple[int, int], ...]
    # 每个单元所属的原始行号（用于统计匹配到了多少条独立歌词行）
    stream_line_idx: Tuple[int, ...]
    # 倒排索引：连续 2-gram 模糊拼音键 -> 起始单元位置列表
    ngram2_pos: Dict[Tuple[str, str], List[int]] = field(default_factory=dict)
    # 供 FTS5 快速筛选候选视频分 P 的特征短语
    fts_anchors: Tuple[str, ...] = ()
    # 每行自己的模糊拼音单元与精确单元
    line_keys: Tuple[Tuple[str, ...], ...] = ()
    line_units: Tuple[Tuple[str, ...], ...] = ()
    line_text_len: Tuple[int, ...] = ()


@dataclass
class LyricsIndex:
    songs: Tuple[CompiledSong, ...]
    # 全局 2-gram -> (song_idx, pos) 列表，用于快速粗召回
    global_ngram2: Dict[Tuple[str, str], List[Tuple[int, int]]]
    # 高频 2-gram 剪枝阈值（避免 "的"+"你" 之类停用词拖慢召回）
    stop_ngrams: frozenset[Tuple[str, str]]


def _extract_fts_anchors(lines: Sequence[str], title: str) -> Tuple[str, ...]:
    """从歌词中挑出高区分度短语，供存量库 FTS5 快速召回候选分 P."""
    seen: Set[str] = set()
    candidates: List[Tuple[int, str]] = []
    # 如果歌名足够有区分度（>=3汉字），加入作为辅助锚点
    t_clean = "".join(ch for ch in title if _CJK_RE.match(ch))
    if len(t_clean) >= 3:
        candidates.append((100, t_clean))

    freq = Counter()
    all_chunks: List[str] = []
    for line in lines:
        for seg in re.split(r"[\s,，.。!！?？]+", line):
            cjk = "".join(ch for ch in seg if _CJK_RE.match(ch))
            if len(cjk) >= 4:
                all_chunks.append(cjk)
                freq[cjk] += 1
    for cjk in all_chunks:
        # 优先中等长度且在歌词内重复出现（副歌）的句段
        score = min(len(cjk), 8) + freq[cjk] * 3
        if 4 <= len(cjk) <= 10:
            candidates.append((score, cjk))
        elif len(cjk) > 10:
            candidates.append((score, cjk[:6]))
            candidates.append((score - 1, cjk[-6:]))

    candidates.sort(key=lambda x: (-x[0], len(x[1])))
    out: List[str] = []
    for _, ph in candidates:
        if ph in seen:
            continue
        seen.add(ph)
        out.append(ph)
        if len(out) >= 14:
            break
    # 全英文歌曲（如 Happy / Wandering Singer）补充高区分度英文短语锚点
    if not out:
        en_freq = Counter(
            line.strip() for line in lines if len(re.findall(r"[A-Za-z]+", line)) >= 3
        )
        for ph, _cnt in en_freq.most_common(10):
            if ph not in seen:
                seen.add(ph)
                out.append(ph)
    return tuple(out)


def _compile_song(entry: Dict[str, Any]) -> Optional[CompiledSong]:
    title = str(entry.get("title") or "").strip()
    raw_lines = [str(x).strip() for x in entry.get("lines") or [] if str(x).strip()]
    if not title or len(raw_lines) < 4:
        return None

    # 去除完全相同的相邻行以外的重复计算不影响跨行顺序，这里保留原始顺序（去连续重复空行）
    joined_parts: List[str] = []
    stream_units: List[str] = []
    stream_line_idx: List[int] = []
    stream_char_spans: List[Tuple[int, int]] = []
    line_units_list: List[Tuple[str, ...]] = []
    line_keys_list: List[Tuple[str, ...]] = []
    line_len_list: List[int] = []

    cursor = 0
    for li, line in enumerate(raw_lines):
        # 拼接时用空格分隔不同歌词行，方便输出时自然可读
        if joined_parts:
            joined_parts.append(" ")
            cursor += 1
        joined_parts.append(line)
        units_with_span = _split_char_units(line)
        u_only = [u for u, _, _ in units_with_span]
        k_only = _units_to_fuzzy_keys(u_only)
        line_units_list.append(tuple(u_only))
        line_keys_list.append(tuple(k_only))
        line_len_list.append(len(u_only))
        for u, s, e in units_with_span:
            stream_units.append(u)
            stream_line_idx.append(li)
            stream_char_spans.append((cursor + s, cursor + e))
        cursor += len(line)

    if len(stream_units) < 12:
        return None

    stream_keys = tuple(_units_to_fuzzy_keys(stream_units))
    ngram2_pos: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for pos in range(len(stream_keys) - 1):
        g = (stream_keys[pos], stream_keys[pos + 1])
        if g[0] and g[1]:
            ngram2_pos[g].append(pos)

    return CompiledSong(
        title=title,
        song_type=str(entry.get("type") or "unknown"),
        singers=tuple(str(x) for x in entry.get("singers") or []),
        lines=tuple(raw_lines),
        joined_text="".join(joined_parts),
        stream_units=tuple(stream_units),
        stream_keys=stream_keys,
        stream_char_spans=tuple(stream_char_spans),
        stream_line_idx=tuple(stream_line_idx),
        ngram2_pos=dict(ngram2_pos),
        fts_anchors=_extract_fts_anchors(raw_lines, title),
        line_keys=tuple(line_keys_list),
        line_units=tuple(line_units_list),
        line_text_len=tuple(line_len_list),
    )


@lru_cache(maxsize=4)
def _load_lyrics_index_cached(path_str: str, mtime_ns: int, size: int) -> LyricsIndex:
    del mtime_ns, size
    data = load_lyrics_library(Path(path_str))
    songs: List[CompiledSong] = []
    global_ng: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    for entry in data.get("songs", []):
        cs = _compile_song(entry)
        if cs is None:
            continue
        si = len(songs)
        songs.append(cs)
        for g, positions in cs.ngram2_pos.items():
            # 同一首歌同一个位置集合加入全局索引
            for p in positions:
                global_ng[g].append((si, p))

    # 剪枝过高频的 2-gram（如 "的"+"你"），防止无意义的候选爆炸
    stop = frozenset(g for g, hits in global_ng.items() if len(hits) > 45)
    return LyricsIndex(songs=tuple(songs), global_ngram2=dict(global_ng), stop_ngrams=stop)


def load_lyrics_index(path: Path = DEFAULT_LYRICS_PATH) -> LyricsIndex:
    p = Path(path)
    if not p.exists():
        return LyricsIndex(songs=(), global_ngram2={}, stop_ngrams=frozenset())
    st = p.stat()
    return _load_lyrics_index_cached(str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))


load_lyrics_index.cache_clear = _load_lyrics_index_cached.cache_clear  # type: ignore[attr-defined]


@dataclass
class SpanMatch:
    song_idx: int
    start_pos: int
    end_pos: int  # exclusive
    line_indices: Set[int]
    fuzzy_sim: float
    weighted_sim: float
    exact_sim: float
    matched_units: int
    canonical_text: str


def _trim_boundary_mismatches(
    q_units: Sequence[str],
    q_keys: Sequence[str],
    s_units: Sequence[str],
    s_keys: Sequence[str],
    s_line_idx: Sequence[int],
    s_off: int,
    e_off: int,
) -> Tuple[int, int]:
    """裁剪对齐片段首尾明显不匹配的跨行凑字（如把上一句句尾「场」或下一句句首「快」误吸进来）.

    重要原则：等长情况下，只有当首尾字跨越了官方歌词行边界（或紧邻英文词导致单元数错位）时才裁剪，
    避免把同一句歌词内合法的误识首字（如「短头发那个」->「粉头发那个」）误裁掉。
    """
    del s_units
    lo, hi = s_off, e_off
    # 如果片段长度大于查询长度，优先裁掉首尾与查询首尾完全不同音的字
    while (hi - lo) > max(4, len(q_keys)):
        head_cost = _fuzzy_key_edit_distance(q_keys[0], s_keys[lo])
        tail_cost = _fuzzy_key_edit_distance(q_keys[-1], s_keys[hi - 1])
        if head_cost >= 0.8 and head_cost >= tail_cost:
            lo += 1
        elif tail_cost >= 0.8:
            hi -= 1
        else:
            break
    # 等长或更长情况下，仅在跨歌词行边界或紧邻英文词时裁剪首尾无关杂字（严禁裁剪已短于查询的片段）
    for _ in range(2):
        if (hi - lo) <= 4 or (hi - lo) < len(q_keys):
            break
        changed = False
        cur_score = _weighted_key_similarity(q_keys, s_keys[lo:hi])
        left_script_mismatch = q_keys[0].startswith("en:") != s_keys[lo].startswith("en:")
        left_cross = (lo + 1 < hi) and (
            s_line_idx[lo] != s_line_idx[lo + 1]
            or (not s_keys[lo].startswith("en:") and s_keys[lo + 1].startswith("en:"))
        )
        left_thresh = 0.84 if (left_script_mismatch and s_line_idx[lo] != s_line_idx[lo + 1]) else 0.90
        if left_cross and _fuzzy_key_edit_distance(q_keys[0], s_keys[lo]) >= left_thresh:
            alt = _weighted_key_similarity(q_keys, s_keys[lo + 1 : hi])
            tol = 0.05 if left_thresh < 0.90 else 0.04
            if alt >= cur_score - tol and (hi - (lo + 1)) >= 4:
                lo += 1
                cur_score = alt
                changed = True
        if (hi - lo) > 4 and (hi - lo) >= len(q_keys):
            right_script_mismatch = q_keys[-1].startswith("en:") != s_keys[hi - 1].startswith("en:")
            right_cross = (hi - 2 >= lo) and (
                s_line_idx[hi - 1] != s_line_idx[hi - 2]
                or (not s_keys[hi - 1].startswith("en:") and s_keys[hi - 2].startswith("en:"))
            )
            right_thresh = 0.84 if (right_script_mismatch and s_line_idx[hi - 1] != s_line_idx[hi - 2]) else 0.90
            if right_cross and _fuzzy_key_edit_distance(q_keys[-1], s_keys[hi - 1]) >= right_thresh:
                alt = _weighted_key_similarity(q_keys, s_keys[lo : hi - 1])
                tol = 0.05 if right_thresh < 0.90 else 0.04
                if alt >= cur_score - tol and ((hi - 1) - lo) >= 4:
                    hi -= 1
                    changed = True
        if not changed:
            break

    # 剥离跨行切片在相邻行半途截断留下的 1~2 单元残片（如「和你一起 辛」截断「辛苦…」，或「it's not 我不想…」截断「If it's not」）
    if (hi - lo) > 4 and s_line_idx[lo] != s_line_idx[hi - 1]:
        last_li = s_line_idx[hi - 1]
        if hi < len(s_line_idx) and s_line_idx[hi] == last_li:
            tail_cnt = 0
            while hi - 1 - tail_cnt >= lo and s_line_idx[hi - 1 - tail_cnt] == last_li:
                tail_cnt += 1
            if tail_cnt <= 2 and (hi - tail_cnt - lo) >= 4:
                hi -= tail_cnt
    if (hi - lo) > 4 and s_line_idx[lo] != s_line_idx[hi - 1]:
        first_li = s_line_idx[lo]
        if lo > 0 and s_line_idx[lo - 1] == first_li:
            head_cnt = 0
            while lo + head_cnt < hi and s_line_idx[lo + head_cnt] == first_li:
                head_cnt += 1
            if head_cnt <= 2 and (hi - (lo + head_cnt)) >= 4:
                lo += head_cnt
    return lo, hi


def _best_span_in_song(
    song: CompiledSong,
    q_units: Sequence[str],
    q_keys: Sequence[str],
    *,
    min_units: int = 4,
    restrict_positions: Optional[Sequence[int]] = None,
) -> Optional[SpanMatch]:
    """在单首歌曲的歌词单元流中，为给定字幕找最佳连续模糊拼音对齐片段."""
    n = len(q_keys)
    if n < min_units or not song.stream_keys:
        return None

    # 候选起始偏移（通过 2-gram 投票，避免 O(n*m) 全扫描）
    offset_votes: Counter[int] = Counter()
    if restrict_positions is not None:
        for p in restrict_positions:
            offset_votes[p] += 1
    else:
        for i in range(n - 1):
            g = (q_keys[i], q_keys[i + 1])
            pos_list = song.ngram2_pos.get(g)
            if not pos_list or len(pos_list) > 25:
                continue
            for p in pos_list:
                offset_votes[p - i] += 1

    if not offset_votes:
        return None

    # 把相近的偏移合并，挑得分最高的 Top-4 起始窗口
    s_len = len(song.stream_keys)
    best: Optional[SpanMatch] = None
    seen_starts: Set[int] = set()
    q_key_set = set(q_keys)
    min_shared = max(2, int(len(q_key_set) * 0.4))
    for est_start, _votes in offset_votes.most_common(4):
        # 避免重复评估紧邻偏移
        bucket = est_start // 2
        if bucket in seen_starts:
            continue
        seen_starts.add(bucket)

        win_lo = max(0, est_start - 2)
        win_hi = min(s_len, est_start + n + 3)
        if win_hi - win_lo < min_units:
            continue

        # 快速预筛：窗口内至少要有足够的相同模糊拼音键，否则跳过昂贵的 DP
        if len(q_key_set.intersection(song.stream_keys[win_lo:win_hi])) < min_shared:
            continue

        # 先用中心对齐估算一次，得分太低直接跳过 ±2 精细边界搜索
        c_s = max(0, min(est_start, s_len - min_units))
        c_e = min(s_len, c_s + n)
        if _weighted_key_similarity(q_keys, song.stream_keys[c_s:c_e], min_sim=0.45) < 0.45:
            continue

        # 精确搜索局部起止边界（允许 ±2 个增删字误差）
        local_best_score = -1.0
        local_best_bounds: Optional[Tuple[int, int, float, float, float]] = None

        max_sl = min(n + 2, win_hi - win_lo)
        min_sl = max(min_units, n - 2)
        for s_off in range(max(0, est_start - 2), min(s_len - min_units + 1, est_start + 3)):
            for length in range(min_sl, max_sl + 1):
                e_off = s_off + length
                if e_off > s_len:
                    break
                sub_k = song.stream_keys[s_off:e_off]
                w_sim = _weighted_key_similarity(
                    q_keys, sub_k, min_sim=max(0.62, local_best_score)
                )
                if w_sim < 0.62:
                    continue
                if w_sim > local_best_score:
                    local_best_score = w_sim
                    f_sim = _key_similarity(q_keys, sub_k)
                    e_sim = _exact_unit_similarity(q_units, song.stream_units[s_off:e_off])
                    local_best_bounds = (s_off, e_off, f_sim, w_sim, e_sim)

        if local_best_bounds is None:
            continue
        s_off, e_off, _f_sim, _w_sim, _e_sim = local_best_bounds
        # 裁剪首尾跨行凑字
        s_off, e_off = _trim_boundary_mismatches(
            q_units, q_keys, song.stream_units, song.stream_keys, song.stream_line_idx, s_off, e_off
        )
        sub_k = song.stream_keys[s_off:e_off]
        w_sim = _weighted_key_similarity(q_keys, sub_k)
        f_sim = _key_similarity(q_keys, sub_k)
        e_sim = _exact_unit_similarity(q_units, song.stream_units[s_off:e_off])
        # 从 joined_text 切片还原官方原字原空格
        char_s = song.stream_char_spans[s_off][0]
        char_e = song.stream_char_spans[e_off - 1][1]
        canon = song.joined_text[char_s:char_e].strip()
        l_idxs = set(song.stream_line_idx[s_off:e_off])
        cand = SpanMatch(
            song_idx=0,
            start_pos=s_off,
            end_pos=e_off,
            line_indices=l_idxs,
            fuzzy_sim=f_sim,
            weighted_sim=w_sim,
            exact_sim=e_sim,
            matched_units=e_off - s_off,
            canonical_text=canon,
        )
        if best is None or (cand.weighted_sim, cand.exact_sim) > (best.weighted_sim, best.exact_sim):
            best = cand
    return best


def _extract_core_text(content: str) -> Tuple[str, str, str]:
    """拆分字幕行前后的 `♪` 音符装饰与核心歌词正文."""
    raw = str(content or "")
    m = _NOTE_WRAP_RE.match(raw)
    if not m:
        return "", raw, ""
    prefix = m.group(1) or ""
    core = (m.group(2) or "").strip()
    suffix = m.group(3) or ""
    # 如果只有前导音符没有尾随音符，保留原有格式
    if prefix and not core:
        return "", raw, ""
    return prefix, core, suffix


def _format_like_original(prefix: str, core_canon: str, suffix: str) -> str:
    # 将连续空格规整为单空格，保持可读
    clean = re.sub(r"\s+", " ", core_canon).strip()
    if not clean:
        return ""
    if prefix or suffix:
        return f"{prefix}{clean}{suffix}"
    return clean


def _has_music_marker(text: str) -> bool:
    return any(ch in text for ch in ("♪", "♫", "♬", "♩"))


def _is_safe_replacement(
    orig_core: str,
    canon: str,
    q_len: int,
    match: SpanMatch,
    *,
    is_music_marked: bool,
    in_dense_cluster: bool,
) -> bool:
    """严格护栏：宁可漏改，绝不把正常口播或另一首歌误改成官方歌词."""
    if not canon or _norm_compare(orig_core) == _norm_compare(canon):
        return False
    # 避免长度差异过大（防吞字/多插废字）
    n_orig = len(_norm_compare(orig_core))
    n_canon = len(_norm_compare(canon))
    if n_orig < 4 or n_canon < 4:
        return False
    if abs(n_orig - n_canon) > max(2, int(n_orig * 0.3)):
        return False
    # 不能把长句强行改短/改长太多，且至少有一定的加权拼音相似度
    if q_len <= 5:
        min_w = 0.80 if (is_music_marked or in_dense_cluster) else 0.90
        return match.weighted_sim >= min_w and match.fuzzy_sim >= 0.60
    if q_len <= 8:
        min_w = 0.72 if (is_music_marked or in_dense_cluster) else 0.80
        return match.weighted_sim >= min_w and match.fuzzy_sim >= 0.48
    min_w = 0.68 if (is_music_marked or in_dense_cluster) else 0.76
    return match.weighted_sim >= min_w and match.fuzzy_sim >= 0.42


def _best_song_cluster_align_for_item(
    song: CompiledSong,
    orig_core: str,
    q_units: Sequence[str],
    q_keys: Sequence[str],
    *,
    is_music_marked: bool,
    in_dense_cluster: bool,
) -> Optional[SpanMatch]:
    """在已验证正在演唱的 song 中，对齐一条字幕行；
    如果整行匹配失败，尝试剥离明显的 1 语境外字再做局部匹配? 这里先用严格整行匹配，
    避免错误吞掉口播插话。若原行特别长（>20字），尝试滑窗定位歌词子串。"""
    n = len(q_keys)
    if n < 4:
        return None
    if n <= 24:
        m = _best_span_in_song(song, q_units, q_keys, min_units=4)
        if m and _is_safe_replacement(
            orig_core,
            m.canonical_text,
            n,
            m,
            is_music_marked=is_music_marked,
            in_dense_cluster=in_dense_cluster,
        ):
            return m
    return None


@dataclass
class LyricCorrectionEdit:
    index: int
    song_title: str
    old_text: str
    new_text: str
    weighted_sim: float
    fuzzy_sim: float


def correct_part_lyrics(
    items: Sequence[Tuple[float, float, str]],
    *,
    lyrics_path: Path = DEFAULT_LYRICS_PATH,
    window_sec: float = 95.0,
    min_cluster_lines: int = 2,
    min_cluster_hits: int = 3,
    min_cluster_units: int = 16,
) -> Tuple[List[str], List[LyricCorrectionEdit]]:
    """对同一分 P 内按时间排序的字幕序列做枝江原创曲歌词纠错.

    Args:
        items: `[(start_sec, end_sec, content), ...]`，建议已按 `start_sec` 升序排列。
    Returns:
        `(new_contents, edits)`，`new_contents` 与 `items` 等长。
    """
    n_items = len(items)
    new_contents = [str(it[2] or "") for it in items]
    if n_items < 2:
        return new_contents, []

    idx = load_lyrics_index(lyrics_path)
    if not idx.songs:
        return new_contents, []

    # 1. 预处理每条字幕的单元与模糊拼音（粗筛用单字缓存 fast=True，提速 50 倍以上）
    #    并用全局 2-gram 倒排快速粗召回 (item_idx -> set of song_idx)
    item_meta: List[Tuple[str, str, str, Tuple[str, ...], Tuple[str, ...], bool]] = []
    song_candidate_items: Dict[int, List[int]] = defaultdict(list)

    for i, (_s, _e, txt) in enumerate(items):
        prefix, core, suffix = _extract_core_text(txt)
        units_span = _split_char_units(core)
        u_only = tuple(u for u, _, _ in units_span)
        k_only = tuple(_units_to_fuzzy_keys(u_only, fast=True))
        is_music = _has_music_marker(txt)
        item_meta.append((prefix, core, suffix, u_only, k_only, is_music))
        if len(k_only) < 4:
            continue
        votes: Counter[int] = Counter()
        for j in range(len(k_only) - 1):
            g = (k_only[j], k_only[j + 1])
            if not g[0] or not g[1] or g in idx.stop_ngrams:
                continue
            hits = idx.global_ngram2.get(g)
            if not hits:
                continue
            seen_s: Set[int] = set()
            for si, _pos in hits:
                if si not in seen_s:
                    seen_s.add(si)
                    votes[si] += 1
        # 至少共享 3 个（短句或音符行至少 2 个）高区分度模糊 2-gram，才认为该行可能属于这首歌
        need_votes = 2 if (is_music or len(k_only) <= 10) else 3
        for si, v in votes.items():
            if v >= need_votes:
                song_candidate_items[si].append(i)

    if not song_candidate_items:
        return new_contents, []

    # 2. 对每个候选歌曲，先做高精度「种子命中」筛选，再按时间窗聚合成演唱簇
    #    只有通过演唱簇验证的时间区间，才允许改写其中的字幕（含容错度稍高的模糊近音行）
    accepted_edits: Dict[int, LyricCorrectionEdit] = {}

    for si, cand_idxs in song_candidate_items.items():
        if len(cand_idxs) < 2:
            continue
        song = idx.songs[si]
        seeds: List[Tuple[int, float, SpanMatch]] = []
        for i in cand_idxs:
            _p, core, _sf, u_only, k_only, is_music = item_meta[i]
            m = _best_span_in_song(song, u_only, k_only, min_units=4)
            if m is None:
                continue
            # 种子判定要求更高，确保真的在唱这首歌
            need_w = 0.78 if is_music else 0.84
            if m.weighted_sim >= need_w and (m.fuzzy_sim >= 0.60 or len(u_only) >= 7):
                seeds.append((i, float(items[i][0]), m))

        if len(seeds) < 2:
            continue

        # 按时间间隔聚类成演唱段（歌可能在一场直播里被唱多次）
        seeds.sort(key=lambda x: x[1])
        clusters: List[List[Tuple[int, float, SpanMatch]]] = [[seeds[0]]]
        for s_item in seeds[1:]:
            if s_item[1] - clusters[-1][-1][1] <= window_sec:
                clusters[-1].append(s_item)
            else:
                clusters.append([s_item])

        for cl in clusters:
            distinct_lines: Set[int] = set()
            total_units = 0
            for _ci, _ts, m in cl:
                distinct_lines.update(m.line_indices)
                total_units += m.matched_units
            strong_music_pair = (
                len(cl) >= 2
                and len(distinct_lines) >= 2
                and sum(1 for ci, _, _ in cl if item_meta[ci][5]) >= 1
                and total_units >= 12
            )
            verified = strong_music_pair or (
                len(cl) >= min_cluster_hits
                and len(distinct_lines) >= min_cluster_lines
                and total_units >= min_cluster_units
            )
            if not verified:
                continue

            # 扩展演唱簇区间 ±22 秒（覆盖前奏/间奏边缘的 1-2 句）
            t_lo = cl[0][1] - 22.0
            t_hi = cl[-1][1] + 22.0
            in_dense = len(cl) >= 4 or total_units >= 28

            # 扫描簇区间内的所有字幕行进行精细对齐纠错
            for i in range(n_items):
                t_i = float(items[i][0])
                if t_i < t_lo:
                    continue
                if t_i > t_hi:
                    break
                prefix, core, suffix, u_only, k_only, is_music = item_meta[i]
                if len(k_only) < 4:
                    continue
                # 至少有一个 2-gram 与该歌曲匹配（避免无端调用编辑距离）
                has_hit = False
                for j in range(len(k_only) - 1):
                    g = (k_only[j], k_only[j + 1])
                    if g[0] and g[1] and g in song.ngram2_pos:
                        has_hit = True
                        break
                if not has_hit:
                    continue

                m = _best_song_cluster_align_for_item(
                    song,
                    core,
                    u_only,
                    k_only,
                    is_music_marked=is_music,
                    in_dense_cluster=in_dense,
                )
                if m is None:
                    continue

                new_text = _format_like_original(prefix, m.canonical_text, suffix)
                old_text = str(items[i][2] or "")
                if not new_text or new_text == old_text:
                    continue
                # 如果已经匹配到其他歌，保留相似度更高者
                prev = accepted_edits.get(i)
                if prev is None or m.weighted_sim > prev.weighted_sim:
                    accepted_edits[i] = LyricCorrectionEdit(
                        index=i,
                        song_title=song.title,
                        old_text=old_text,
                        new_text=new_text,
                        weighted_sim=round(m.weighted_sim, 3),
                        fuzzy_sim=round(m.fuzzy_sim, 3),
                    )

    edits = sorted(accepted_edits.values(), key=lambda e: e.index)
    for e in edits:
        new_contents[e.index] = e.new_text
    return new_contents, edits


def correct_subtitle_rows(
    rows: Sequence[Any],
    *,
    lyrics_path: Path = DEFAULT_LYRICS_PATH,
) -> Tuple[List[Any], List[LyricCorrectionEdit]]:
    """对 `SubtitleRow` 列表就地构造纠错后的新列表（供入库管道调用）."""
    if len(rows) < 2:
        return list(rows), []
    indexed = sorted(enumerate(rows), key=lambda x: (float(x[1].start_sec), float(x[1].end_sec)))
    items = [(float(r.start_sec), float(r.end_sec), str(r.content)) for _i, r in indexed]
    new_contents, edits = correct_part_lyrics(items, lyrics_path=lyrics_path)
    if not edits:
        return list(rows), []

    out = list(rows)
    for e in edits:
        orig_idx, row = indexed[e.index]
        from dataclasses import replace

        out[orig_idx] = replace(row, content=new_contents[e.index])
    return out, edits


def _worker_scan_parts(
    db_path_str: str,
    lyrics_path_str: str,
    parts: Sequence[Tuple[str, int]],
) -> List[Tuple[str, int, List[Tuple[int, float, str, str, str, float]]]]:
    """子进程只读扫描一批分 P，返回每个命中分 P 的 (bvid, page, edits)（绝不并发写库）."""
    uri = f"file:{Path(db_path_str).resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0)
    results: List[Tuple[str, int, List[Tuple[int, float, str, str, str, float]]]] = []
    lp = Path(lyrics_path_str)
    try:
        for bvid, page in parts:
            rows = conn.execute(
                """
                SELECT id, start_sec, end_sec, content
                  FROM subtitles
                 WHERE bvid = ? AND page = ?
                 ORDER BY start_sec ASC, id ASC
                """,
                (bvid, page),
            ).fetchall()
            if len(rows) < 2:
                continue
            items = [(float(r[1]), float(r[2]), str(r[3])) for r in rows]
            _new_c, edits = correct_part_lyrics(items, lyrics_path=lp)
            if not edits:
                continue
            packed = [
                (
                    int(rows[e.index][0]),
                    items[e.index][0],
                    e.song_title,
                    e.old_text,
                    e.new_text,
                    e.weighted_sim,
                )
                for e in edits
            ]
            results.append((bvid, page, packed))
    finally:
        conn.close()
    return results


def run_corpus_lyric_correction(
    db: CorpusDB,
    *,
    dry_run: bool = False,
    lyrics_path: Path = DEFAULT_LYRICS_PATH,
    progress_cb: Optional[ProgressCallback] = None,
    song_filter: Optional[Sequence[str]] = None,
    limit_parts: Optional[int] = None,
    scan_all: bool = False,
    workers: int = 1,
) -> Dict[str, Any]:
    """对存量数据库执行枝江原创曲歌词对齐纠错（默认 FTS5 定位，可选全分 P 多进程扫描）."""
    t0 = time.perf_counter()
    idx = load_lyrics_index(lyrics_path)

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    if not idx.songs:
        return {"dry_run": dry_run, "error": "lyrics_library_empty"}

    filter_set = {s.strip().lower() for s in song_filter if s.strip()} if song_filter else None

    # 1. 定位候选 (bvid, page)
    candidate_parts: Set[Tuple[str, int]] = set()
    song_part_hits: Dict[str, int] = {}
    with db.session() as conn:
        if scan_all and filter_set is None:
            for r in conn.execute(
                "SELECT bvid, page FROM videos WHERE line_count >= 2 ORDER BY bvid, page"
            ).fetchall():
                candidate_parts.add((str(r[0]), int(r[1])))
        else:
            for song in idx.songs:
                if filter_set is not None and song.title.lower() not in filter_set:
                    continue
                part_counter: Counter[Tuple[str, int]] = Counter()
                for anchor in song.fts_anchors:
                    q = build_fts_query(anchor)
                    if not q:
                        continue
                    rows = conn.execute(
                        """
                        SELECT DISTINCT s.bvid, s.page
                          FROM subtitles_fts f
                          CROSS JOIN subtitles s ON s.id = f.rowid
                         WHERE subtitles_fts MATCH ?
                        """,
                        (q,),
                    ).fetchall()
                    for r in rows:
                        part_counter[(str(r[0]), int(r[1]))] += 1
                picked = {k for k, cnt in part_counter.items() if cnt >= 2}
                if picked:
                    song_part_hits[song.title] = len(picked)
                    candidate_parts.update(picked)

    sorted_parts = sorted(candidate_parts)
    if limit_parts is not None and limit_parts > 0:
        sorted_parts = sorted_parts[:limit_parts]
    mode_label = "全库分 P" if (scan_all and filter_set is None) else "FTS5 候选分 P"
    emit(f"{mode_label}定位完成：{len(sorted_parts)} 个分 P（耗时 {time.perf_counter() - t0:.1f}s）")

    # 2. 扫描并收集待修正列表（支持多进程只读并行，主进程串行落库）
    parts_modified = 0
    updated_count = 0
    dedup_deleted = 0
    by_song: Counter[str] = Counter()
    samples: List[Dict[str, Any]] = []

    def _apply_part_edits(
        bvid: str,
        page: int,
        packed_edits: List[Tuple[int, float, str, str, str, float]],
    ) -> None:
        nonlocal parts_modified, updated_count, dedup_deleted
        if filter_set is not None:
            packed_edits = [e for e in packed_edits if e[2].lower() in filter_set]
        if not packed_edits:
            return
        parts_modified += 1
        for sid, start_sec, song_title, old_text, new_text, w_sim in packed_edits:
            by_song[song_title] += 1
            if len(samples) < 40:
                samples.append(
                    {
                        "bvid": bvid,
                        "page": page,
                        "start_sec": start_sec,
                        "song": song_title,
                        "sim": w_sim,
                        "old": old_text,
                        "new": new_text,
                    }
                )
        if not dry_run:
            with db.session() as conn:
                for sid, _start_sec, _song_title, _old_text, new_text, _w_sim in packed_edits:
                    try:
                        conn.execute(
                            "UPDATE subtitles SET content = ?, content_fts = ? WHERE id = ?",
                            (new_text, tokenize_for_fts(new_text), sid),
                        )
                        updated_count += 1
                    except sqlite3.IntegrityError:
                        conn.execute("DELETE FROM subtitles WHERE id = ?", (sid,))
                        dedup_deleted += 1
                conn.execute(
                    """
                    UPDATE videos
                       SET line_count = (SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?),
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (bvid, page, bvid, page),
                )
        else:
            updated_count += len(packed_edits)

    eff_workers = max(1, min(int(workers or 1), os.cpu_count() or 1, 12))
    if eff_workers > 1 and len(sorted_parts) >= 20:
        chunk_size = 24
        chunks = [
            sorted_parts[i : i + chunk_size]
            for i in range(0, len(sorted_parts), chunk_size)
        ]
        done_parts = 0
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            futs = [
                pool.submit(_worker_scan_parts, str(db.db_path), str(lyrics_path), ch)
                for ch in chunks
            ]
            for fut in as_completed(futs):
                batch_res = fut.result()
                done_parts = min(len(sorted_parts), done_parts + chunk_size)
                for bvid, page, packed in batch_res:
                    _apply_part_edits(bvid, page, packed)
                if done_parts % 240 < chunk_size or done_parts == len(sorted_parts):
                    emit(
                        f"[歌词纠错 {done_parts}/{len(sorted_parts)}] 命中分P: {parts_modified} | "
                        f"{'拟修正' if dry_run else '已修正'}: {updated_count} 条 | 耗时: {time.perf_counter() - t0:.1f}s"
                    )
    else:
        for pi, (bvid, page) in enumerate(sorted_parts, 1):
            batch_res = _worker_scan_parts(str(db.db_path), str(lyrics_path), [(bvid, page)])
            for b, p, packed in batch_res:
                _apply_part_edits(b, p, packed)
            if pi % 200 == 0 or pi == len(sorted_parts):
                emit(
                    f"[歌词纠错 {pi}/{len(sorted_parts)}] 命中分P: {parts_modified} | "
                    f"{'拟修正' if dry_run else '已修正'}: {updated_count} 条 | 耗时: {time.perf_counter() - t0:.1f}s"
                )

    elapsed = round(time.perf_counter() - t0, 2)
    emit(
        f"歌词批量{'预览' if dry_run else '纠错'}完成："
        f"扫描 {len(sorted_parts)} 个分 P，改动 {parts_modified} 个分 P，"
        f"修正 {updated_count} 条，去重删除 {dedup_deleted} 条（总耗时 {elapsed}s）"
    )
    return {
        "dry_run": dry_run,
        "candidate_parts": len(sorted_parts),
        "parts_modified": parts_modified,
        "updated": updated_count,
        "dedup_deleted": dedup_deleted,
        "elapsed_sec": elapsed,
        "song_part_hits": song_part_hits,
        "updated_by_song": dict(by_song.most_common()),
        "samples": samples,
    }
