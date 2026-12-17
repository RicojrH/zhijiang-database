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

    # 2. 主轨：保留不在官方中文演唱覆盖区内的 Qwen3 字幕
    kept_q: List[Dict[str, Any]] = []
    for q in q_list:
        qs, qe = float(q["start_sec"]), float(q["end_sec"])
        if _in_singing_region(qs, qe):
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
    #    - 在官方中文演唱覆盖区内：采用官方有效演唱/歌词行；
    #    - 在普通口语区：采用与 Qwen3 主轨无显著时间重叠且无文本重复的官方非音乐口语行（填补 Qwen3 漏段）。
    rescued_o: List[Dict[str, Any]] = []
    for idx, o in enumerate(o_list):
        os_, oe = float(o["start_sec"]), float(o["end_sec"])
        content = str(o.get("content") or "")
        is_music = "♪" in content

        if is_music:
            if idx not in valid_music_idx:
                continue
            if _in_singing_region(os_, oe):
                item = dict(o)
                item["source"] = FUSED_SUBTITLE_SOURCE
                item["_origin"] = "official_singing"
                rescued_o.append(item)
                stats.official_singing_kept += 1
                continue
            # 演唱覆盖区之外的零星有效中文 ♪ 行：仅在 Qwen3 完全无覆盖时补入
            ov_q = _query_q_window(os_, oe)
            ov = sum(_interval_overlap(os_, oe, float(q["start_sec"]), float(q["end_sec"])) for q in ov_q)
            dur = max(0.05, oe - os_)
            if ov / dur < 0.15:
                item = dict(o)
                item["source"] = FUSED_SUBTITLE_SOURCE
                item["_origin"] = "official_singing"
                rescued_o.append(item)
                stats.official_singing_kept += 1
            continue

        # 非音乐行：若落在演唱覆盖区内，说明是歌曲间插话/歌词补句，直接保留
        if _in_singing_region(os_, oe):
            item = dict(o)
            item["source"] = FUSED_SUBTITLE_SOURCE
            item["_origin"] = "official_singing"
            rescued_o.append(item)
            stats.official_singing_kept += 1
            continue

        # 普通口语区：检测与 Qwen3 主轨的时间重叠 + 文本重复
        dur = max(0.05, oe - os_)
        nearby_q = _query_q_window(os_ - 2.2, oe + 2.2)
        ov = sum(_interval_overlap(os_, oe, float(q["start_sec"]), float(q["end_sec"])) for q in nearby_q)
        if (ov / dur) >= 0.30 or ov >= 0.65:
            continue

        o_norm = _norm_text(content)
        if not o_norm:
            continue

        is_dup = False
        if nearby_q:
            combined_q_norm = "".join(_norm_text(str(q["content"])) for q in nearby_q)
            if len(o_norm) >= 3 and o_norm in combined_q_norm:
                is_dup = True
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
        if is_dup:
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
        item["_origin"] = "official_gap"
        rescued_o.append(item)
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
            for d in (*q_list, *o_list)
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
