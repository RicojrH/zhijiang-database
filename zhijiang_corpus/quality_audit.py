"""字幕质量自动体检与结构性脏数据自愈清理模块.

能力：
  1. `audit_subtitles_quality`: 基于拼音同音碰撞雷达 + 结构异常检测，对指定分 P 或近期场次
     快速定位可疑同音错字、重叠重复行与极短碎片风暴，支持入库后自动质检告警；
  2. `clean_structural_anomalies`: 幂等安全清理全库或近期分 P 中的微短重复碎片风暴
     （如连续 0.08s 刷屏）与高度重叠重复残片，严格保护所有 manual_* 人工精校行并同步 FTS5。
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import PROJECT_ROOT
from .db import CorpusDB, is_manual_subtitle_source
from .tokenizer import tokenize_for_fts

try:
    from pypinyin import Style as _PyStyle, lazy_pinyin as _lazy_pinyin
except ImportError:  # pragma: no cover
    _PyStyle = None
    _lazy_pinyin = None

DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "correction_rules.json"
_CJK_RUN_3_RE = re.compile(r"[\u4e00-\u9fff]{3,}")
_PURE_CJK_3_6_RE = re.compile(r"^[\u4e00-\u9fff]{3,6}$")
_NORM_ALNUM_CJK_RE = re.compile(r"[^\u4e00-\u9fff0-9a-zA-Z]+")

# 已知高频跨词切分白名单（避免审计报告里混入“一个人是/你们先打”等日常合法短语）
_AUDIT_BENIGN_SUBSTRINGS = frozenset({
    "个人是", "个人似", "个人死", "个人实", "个人事", "个人视", "个人十", "个人适", "个人使",
    "个人试", "个人失", "个人思", "个人时", "个人私", "个人四", "个认识", "气也是", "期也是",
    "器也是", "七也是", "起也是", "奇也是", "弃也是", "们先打", "们想打", "们先答", "们先大",
    "首歌这", "先你要", "想你要", "像你要", "小琳的直", "晚知道", "王知道", "晚向晚", "玩向晚",
    "玩想玩", "往嘉然", "望嘉然", "一个混", "一个婚", "一个昏", "保洁阿姨", "连在一起", "黏在一起",
    "试资格", "师资格", "驶资格", "为你来", "把老师", "把老实", "来老师", "赖老师", "小心试",
    "小心失", "小心使", "直播见", "直播剪", "直播讲", "互相分", "只加一", "子夹一", "子加一",
    "值加一", "大师之", "糖吃完", "本不足", "你会突", "里会突", "唤醒自", "唤醒之", "也曾消散",
    "曾消散", "成小山", "心旷神怡", "打丝之", "我的师姐", "也支撑", "大利亚", "大利呀",
})


def _fuzzy_py(py: str) -> str:
    s = py
    if s.startswith(("zh", "ch", "sh")):
        s = s[0] + s[2:]
    elif s.startswith("l"):
        s = "n" + s[1:]
    if s.endswith(("ang", "eng", "ing")):
        s = s[:-1]
    return s


def _load_audit_targets(rules_path: Path = DEFAULT_RULES_PATH) -> Set[str]:
    targets: Set[str] = set()
    if rules_path.exists():
        raw = json.loads(rules_path.read_text(encoding="utf-8"))
        for r in raw.get("replace_rules", []):
            t = str(r.get("target") or "").strip()
            if _PURE_CJK_3_6_RE.match(t):
                targets.add(t)
        for grp in raw.get("fuzzy_groups", []):
            if grp:
                t = str(grp[0]).strip()
                if _PURE_CJK_3_6_RE.match(t):
                    targets.add(t)
    return targets


def _norm_key(text: str) -> str:
    return _NORM_ALNUM_CJK_RE.sub("", (text or "").lower())


def audit_subtitles_quality(
    db: CorpusDB,
    *,
    bvid: Optional[str] = None,
    days: int = 7,
    min_count: int = 2,
    top_n: int = 40,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> Dict[str, Any]:
    """对指定 BV 或近 N 天字幕执行同音错字雷达 + 重叠/碎片结构体检."""
    t0 = time.monotonic()
    where_clauses: List[str] = []
    params: List[Any] = []
    if bvid:
        where_clauses.append("bvid = ?")
        params.append(bvid.strip())
    elif days > 0:
        since = (datetime.now() - timedelta(days=int(days))).strftime("%Y-%m-%d")
        where_clauses.append("pub_date >= ?")
        params.append(since)
    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    targets = _load_audit_targets(rules_path)
    exact_map: Dict[Tuple[str, ...], str] = {}
    fuzzy_map: Dict[Tuple[str, ...], str] = {}
    if _lazy_pinyin is not None and _PyStyle is not None:
        for w in sorted(targets):
            ep = tuple(_lazy_pinyin(w, style=_PyStyle.NORMAL))
            exact_map.setdefault(ep, w)
            fp = tuple(_fuzzy_py(p) for p in ep)
            fuzzy_map.setdefault(fp, w)

    char_cache: Dict[str, Tuple[str, str]] = {}

    def _get_py(ch: str) -> Tuple[str, str]:
        hit = char_cache.get(ch)
        if hit is None:
            ep = _lazy_pinyin(ch, style=_PyStyle.NORMAL)[0]  # type: ignore[misc]
            hit = (ep, _fuzzy_py(ep))
            char_cache[ch] = hit
        return hit

    cand_counts: Counter[Tuple[str, str]] = Counter()
    cand_examples: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    overlap_dups = 0
    micro_repeat_lines = 0
    parts_seen: Set[Tuple[str, int]] = set()
    rows_scanned = 0

    prev_part: Optional[Tuple[str, int]] = None
    prev_end = -1.0
    prev_norm = ""
    burst_streak = 0

    with db.session() as conn:
        sql = (
            "SELECT id, bvid, page, pub_date, up_name, start_sec, end_sec, content "
            f"FROM subtitles {where_sql} ORDER BY bvid, page, start_sec, id"
        )
        for row in conn.execute(sql, params):
            rows_scanned += 1
            part = (str(row["bvid"]), int(row["page"]))
            parts_seen.add(part)
            s_sec = float(row["start_sec"])
            e_sec = float(row["end_sec"])
            content = str(row["content"] or "")
            norm = _norm_key(content)

            if part == prev_part:
                if s_sec < prev_end - 0.15 and norm and prev_norm and (
                    norm == prev_norm or norm in prev_norm or prev_norm in norm
                ):
                    overlap_dups += 1
                if norm and norm == prev_norm and len(norm) <= 4 and (s_sec - prev_end) <= 0.45 and (e_sec - s_sec) < 0.6:
                    burst_streak += 1
                    if burst_streak >= 2:
                        micro_repeat_lines += 1
                else:
                    burst_streak = 0
            else:
                prev_part = part
                burst_streak = 0
            prev_end = e_sec
            prev_norm = norm

            if exact_map:
                for m in _CJK_RUN_3_RE.finditer(content):
                    run = m.group(0)
                    n = len(run)
                    ep_t = tuple(_get_py(c)[0] for c in run)
                    fp_t = tuple(_get_py(c)[1] for c in run)
                    for L in (3, 4, 5):
                        if L > n:
                            break
                        for i in range(n - L + 1):
                            sub = run[i : i + L]
                            if sub in targets or sub in _AUDIT_BENIGN_SUBSTRINGS:
                                continue
                            tgt = exact_map.get(ep_t[i : i + L]) or fuzzy_map.get(fp_t[i : i + L])
                            if tgt:
                                key = (sub, tgt)
                                cand_counts[key] += 1
                                if len(cand_examples[key]) < 3:
                                    cand_examples[key].append(
                                        {
                                            "bvid": part[0],
                                            "page": part[1],
                                            "pub_date": str(row["pub_date"]),
                                            "up_name": str(row["up_name"]),
                                            "start_sec": round(s_sec, 1),
                                            "content": content[:80],
                                        }
                                    )

    suspects = [
        {"wrong": w, "target": t, "count": c, "examples": cand_examples[(w, t)]}
        for (w, t), c in cand_counts.most_common(top_n)
        if c >= min_count
    ]
    return {
        "scope": bvid or (f"last_{days}_days" if days > 0 else "all"),
        "parts_scanned": len(parts_seen),
        "rows_scanned": rows_scanned,
        "overlap_dup_pairs": overlap_dups,
        "micro_repeat_lines": micro_repeat_lines,
        "suspect_homophones": suspects,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def _join_burst_pieces(pieces: Sequence[str]) -> str:
    out: List[str] = []
    for p in pieces:
        s = p.strip()
        if not s:
            continue
        if out and out[-1][-1].isascii() and out[-1][-1].isalnum() and s[0].isascii() and s[0].isalnum():
            out.append(" " + s)
        else:
            out.append(s)
    return "".join(out)


def _ordered_subseq_ratio(short_s: str, long_s: str) -> float:
    """计算 short_s 字符按顺序落入 long_s 的比例，用于识别歌词残影与滑窗循环重影."""
    if not short_s or not long_s:
        return 0.0
    it = iter(long_s)
    hit = 0
    for ch in short_s:
        for c2 in it:
            if c2 == ch:
                hit += 1
                break
    return hit / len(short_s)


def _clean_part_rows(
    rows: List[Dict[str, Any]],
) -> Tuple[List[Tuple[str, str, float, int]], List[int], int, int, List[Dict[str, Any]]]:
    """对单个分 P 的字幕行执行 Pass A（微短重复风暴折叠）与 Pass B（重叠重复残片去重）."""
    updates: List[Tuple[str, str, float, int]] = []
    deletes: List[int] = []
    samples: List[Dict[str, Any]] = []
    burst_deleted = 0
    overlap_deleted = 0

    # --- Pass A: 微短重复风暴折叠 ---
    surviving: List[Dict[str, Any]] = []
    n = len(rows)
    i = 0
    while i < n:
        r0 = rows[i]
        norm0 = _norm_key(r0["content"])
        if r0["is_manual"] or not norm0 or len(norm0) > 4:
            surviving.append(r0)
            i += 1
            continue

        j = i + 1
        micro_hits = 1 if (r0["end_sec"] - r0["start_sec"]) < 0.65 else 0
        while j < n:
            rj = rows[j]
            if rj["is_manual"]:
                break
            if _norm_key(rj["content"]) != norm0:
                break
            gap = rj["start_sec"] - rows[j - 1]["end_sec"]
            if gap > 0.45:
                break
            if (rj["end_sec"] - rj["start_sec"]) < 0.65 or gap < 0.0:
                micro_hits += 1
            j += 1

        run_len = j - i
        if run_len >= 3 and micro_hits >= 2:
            # 按单行 <=24 字且 <=4.5s 分组折叠
            k = i
            while k < j:
                keep = dict(rows[k])
                pieces = [keep["content"]]
                end_sec = keep["end_sec"]
                absorbed: List[int] = []
                m = k + 1
                while m < j:
                    cand = rows[m]
                    joined = _join_burst_pieces(pieces + [cand["content"]])
                    if len(joined) > 24 or (cand["end_sec"] - keep["start_sec"]) > 4.5:
                        break
                    pieces.append(cand["content"])
                    end_sec = max(end_sec, cand["end_sec"])
                    absorbed.append(cand["id"])
                    m += 1
                if absorbed:
                    new_text = _join_burst_pieces(pieces)
                    keep["content"] = new_text
                    keep["end_sec"] = round(end_sec, 2)
                    updates.append((new_text, tokenize_for_fts(new_text), keep["end_sec"], keep["id"]))
                    deletes.extend(absorbed)
                    burst_deleted += len(absorbed)
                    if len(samples) < 3:
                        samples.append({"kind": "burst", "bvid": keep["bvid"], "page": keep["page"], "text": new_text, "merged": len(absorbed) + 1})
                surviving.append(keep)
                k = m
            i = j
        else:
            surviving.extend(rows[i:j])
            i = j

    # --- Pass B: 重叠重复残片去重 ---
    kept: List[Dict[str, Any]] = []
    for cur in surviving:
        if not kept:
            kept.append(cur)
            continue
        prev = kept[-1]
        if prev["is_manual"] and cur["is_manual"]:
            kept.append(cur)
            continue

        s1, e1 = prev["start_sec"], prev["end_sec"]
        s2, e2 = cur["start_sec"], cur["end_sec"]
        ov = min(e1, e2) - max(s1, s2)
        d1 = max(0.05, e1 - s1)
        d2 = max(0.05, e2 - s2)
        min_d = min(d1, d2)
        if ov < 0.20 and not (ov > 0.05 and (ov / min_d) >= 0.70):
            kept.append(cur)
            continue

        n1 = _norm_key(prev["content"])
        n2 = _norm_key(cur["content"])
        if not n1 or not n2:
            kept.append(cur)
            continue

        drop_which: Optional[str] = None
        if n1 == n2:
            if prev["is_manual"]:
                drop_which = "cur"
            elif cur["is_manual"]:
                drop_which = "prev"
            elif len(cur["content"]) > len(prev["content"]):
                drop_which = "prev"
            else:
                drop_which = "cur"
        elif n2 in n1 and not cur["is_manual"]:
            if (len(n2) <= 1 and len(n1) >= 3) or (len(n2) >= 2 and (ov / d2) >= 0.85):
                drop_which = "cur"
        elif n1 in n2 and not prev["is_manual"]:
            if (len(n1) <= 1 and len(n2) >= 3) or (len(n1) >= 2 and (ov / d1) >= 0.85):
                drop_which = "prev"
        else:
            p_music = "♪" in prev["content"]
            c_music = "♪" in cur["content"]
            # 1) 歌词行与同时段口语轨 ASR 残缺重影（如 '♪ 冷酷的眼神眨也不眨 ♪' vs '眼神不眨。'）
            if p_music and not c_music and not cur["is_manual"] and len(n2) >= 3 and len(n1) > len(n2):
                if ov >= 0.45 and (ov / d2) >= 0.80 and _ordered_subseq_ratio(n2, n1) >= 0.80:
                    drop_which = "cur"
            elif c_music and not p_music and not prev["is_manual"] and len(n1) >= 3 and len(n2) > len(n1):
                if ov >= 0.45 and (ov / d1) >= 0.80 and _ordered_subseq_ratio(n1, n2) >= 0.80:
                    drop_which = "prev"
            # 2) 长滑窗循环复读重影（如 2.5s 滑窗重复 '元宵汤圆闹元宵...' / 'That's the way that I feel...'）
            elif ov >= 1.50 and (ov / min_d) >= 0.65 and len(n1) >= 18 and len(n2) >= 18:
                short_n, long_n = (n2, n1) if len(n2) <= len(n1) else (n1, n2)
                if short_n[:14] in (long_n + long_n) and _ordered_subseq_ratio(short_n, long_n) >= 0.88:
                    if len(n2) <= len(n1) and not cur["is_manual"]:
                        drop_which = "cur"
                    elif not prev["is_manual"]:
                        drop_which = "prev"

        if drop_which == "cur":
            deletes.append(cur["id"])
            overlap_deleted += 1
            if len(samples) < 5:
                samples.append({"kind": "overlap", "bvid": cur["bvid"], "page": cur["page"], "dropped": cur["content"][:40], "kept": prev["content"][:40]})
        elif drop_which == "prev":
            deletes.append(prev["id"])
            overlap_deleted += 1
            if len(samples) < 5:
                samples.append({"kind": "overlap", "bvid": prev["bvid"], "page": prev["page"], "dropped": prev["content"][:40], "kept": cur["content"][:40]})
            kept[-1] = cur
        else:
            kept.append(cur)

    # --- Pass C: 零时长/倒挂时间戳自愈（end_sec <= start_sec -> 正时长） ---
    updated_ids = {u[3] for u in updates}
    deleted_ids = set(deletes)
    for idx_k, row_k in enumerate(kept):
        if row_k["id"] in deleted_ids:
            continue
        if row_k["end_sec"] <= row_k["start_sec"]:
            est_dur = max(0.30, min(1.80, len(row_k["content"]) * 0.16))
            new_end = round(row_k["start_sec"] + est_dur, 2)
            if idx_k + 1 < len(kept) and kept[idx_k + 1]["start_sec"] > row_k["start_sec"] + 0.20:
                new_end = round(min(new_end, kept[idx_k + 1]["start_sec"]), 2)
            new_end = max(round(row_k["start_sec"] + 0.20, 2), new_end)
            row_k["end_sec"] = new_end
            if row_k["id"] in updated_ids:
                updates = [
                    (txt, fts, new_end, uid) if uid == row_k["id"] else (txt, fts, uend, uid)
                    for (txt, fts, uend, uid) in updates
                ]
            else:
                updates.append((row_k["content"], tokenize_for_fts(row_k["content"]), new_end, row_k["id"]))

    return updates, deletes, burst_deleted, overlap_deleted, samples


def clean_structural_anomalies(
    db: CorpusDB,
    *,
    bvid: Optional[str] = None,
    days: int = 0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """幂等安全清理微短重复风暴与重叠重复残片，严格保护 manual_* 并同步 FTS5/line_count."""
    t0 = time.monotonic()
    where_clauses: List[str] = []
    params: List[Any] = []
    if bvid:
        where_clauses.append("bvid = ?")
        params.append(bvid.strip())
    elif days > 0:
        since = (datetime.now() - timedelta(days=int(days))).strftime("%Y-%m-%d")
        where_clauses.append("pub_date >= ?")
        params.append(since)
    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    parts_scanned = 0
    parts_modified = 0
    rows_updated = 0
    burst_deleted_total = 0
    overlap_deleted_total = 0
    all_samples: List[Dict[str, Any]] = []

    def _flush_part(
        write_conn: Any,
        part_key: Tuple[str, int],
        part_rows: List[Dict[str, Any]],
    ) -> None:
        nonlocal parts_scanned, parts_modified, rows_updated, burst_deleted_total, overlap_deleted_total
        parts_scanned += 1
        updates, deletes, b_del, o_del, samples = _clean_part_rows(part_rows)
        if not updates and not deletes:
            return
        parts_modified += 1
        rows_updated += len(updates)
        burst_deleted_total += b_del
        overlap_deleted_total += o_del
        if len(all_samples) < 20:
            all_samples.extend(samples[: max(0, 20 - len(all_samples))])
        if dry_run:
            return
        if updates:
            write_conn.executemany(
                "UPDATE subtitles SET content = ?, content_fts = ?, end_sec = ? WHERE id = ?",
                updates,
            )
        if deletes:
            # 去重避免重复删除，同时剔除可能被 Pass B 删除的 Pass A 已更新行（SQLite DELETE 自动同步 FTS5）
            del_ids = sorted(set(deletes))
            for idx in range(0, len(del_ids), 500):
                chunk = del_ids[idx : idx + 500]
                placeholders = ",".join("?" for _ in chunk)
                write_conn.execute(f"DELETE FROM subtitles WHERE id IN ({placeholders})", chunk)
        pbvid, ppage = part_key
        write_conn.execute(
            """
            UPDATE videos
               SET line_count = (SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?),
                   updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
             WHERE bvid = ? AND page = ?
            """,
            (pbvid, ppage, pbvid, ppage),
        )

    with db.session() as conn:
        parts_sql = f"SELECT DISTINCT bvid, page FROM subtitles {where_sql} ORDER BY bvid, page"
        part_keys = [(str(r["bvid"]), int(r["page"])) for r in conn.execute(parts_sql, params).fetchall()]

    for idx, pk in enumerate(part_keys, start=1):
        with db.session() as conn:
            part_rows = [
                {
                    "id": int(r["id"]),
                    "bvid": pk[0],
                    "page": pk[1],
                    "start_sec": float(r["start_sec"]),
                    "end_sec": float(r["end_sec"]),
                    "content": str(r["content"] or ""),
                    "is_manual": is_manual_subtitle_source(r["source"]),
                }
                for r in conn.execute(
                    "SELECT id, start_sec, end_sec, content, source FROM subtitles "
                    "WHERE bvid = ? AND page = ? ORDER BY start_sec, id",
                    pk,
                ).fetchall()
            ]
            if part_rows:
                _flush_part(conn, pk, part_rows)

    return {
        "scope": bvid or (f"last_{days}_days" if days > 0 else "all"),
        "dry_run": bool(dry_run),
        "parts_scanned": parts_scanned,
        "parts_modified": parts_modified,
        "rows_updated": rows_updated,
        "burst_deleted": burst_deleted_total,
        "overlap_deleted": overlap_deleted_total,
        "total_deleted": burst_deleted_total + overlap_deleted_total,
        "samples": all_samples,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
