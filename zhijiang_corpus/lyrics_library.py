"""枝江成员原创曲（个人单曲 / 双人曲 / 团曲）官方歌词库：抓取、清洗、发现新歌.

歌词库文件：config/lyrics/zhijiang_original_songs.json
  {
    "version": 1,
    "songs": [
      {"title": "超级敏感", "type": "group", "singers": ["A-SOUL"], "release_date": "2021-05-06",
       "qqmusic_mid": "003Ug3lO02lFZN", "netease_id": 1841611653, "source": "qqmusic:...",
       "lines": ["整颗心 变得有点嗨 oh 都是你", ...]}
    ]
  }

用法（CLI）：
  python -m zhijiang_corpus.cli update-lyrics             # 为缺少歌词的条目抓取官方歌词
  python -m zhijiang_corpus.cli update-lyrics --refresh   # 全量重新抓取
  python -m zhijiang_corpus.cli update-lyrics --discover  # 列出 QQ 音乐上成员新发布、但尚未收录的歌曲
  python -m zhijiang_corpus.cli update-lyrics --add-qq <songmid> --type solo --singers 嘉然
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from .config import PROJECT_ROOT

DEFAULT_LYRICS_PATH = PROJECT_ROOT / "config" / "lyrics" / "zhijiang_original_songs.json"

MEMBER_NAMES = ("嘉然", "贝拉", "乃琳", "向晚", "心宜", "思诺", "珈乐")
# QQ 音乐官方艺人账号（用于 --discover 发现新歌）
QQ_OFFICIAL_SINGERS = {
    "A-SOUL": "001tDpAm2KhllD",
    "嘉然": "002HeNbC4JZrB6",
    "贝拉": "004fn8fe0UQjwD",
    "乃琳": "002ULkSt29TCLV",
    "向晚": "001Rw4B31PvjUm",
    "心宜": "001rm8vR3nSN9y",
    "思诺": "000CUXPR2Uftsi",
}

_QQ_API = "https://u.y.qq.com/cgi-bin/musicu.fcg"
_QQ_HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://y.qq.com/"}
_NE_HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://music.163.com/"}

_LRC_TS_RE = re.compile(r"\[(\d+):(\d+)(?:[.:](\d+))?\]")
_LRC_TAG_RE = re.compile(r"^\[[A-Za-z]+:.*\]$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
# 段首演唱者标注：A（向晚）： / B+E： / 合： / 贝拉/乃琳： / 嘉然Diana： / RAP：
_MEMBER_ALT = "|".join(MEMBER_NAMES)
_PART_LABEL_RE = re.compile(
    r"^\s*(?:"
    r"[A-E](?:\s*[+＋/&]\s*[A-E])*(?:\s*[（(][^）)]{1,8}[）)])?"
    r"|合唱?|全员|RAP|Rap|rap|All|ALL"
    rf"|(?:(?:{_MEMBER_ALT})[A-Za-z]*|泠鸢yousa)(?:\s*[/&+、]\s*(?:(?:{_MEMBER_ALT})[A-Za-z]*|泠鸢yousa))*"
    r")\s*[:：]\s*"
)
# 行内括号中的演唱者标注：（嘉然：像微光 温暖依靠）/ (合: 奏响)
_INLINE_LABEL_RE = re.compile(
    rf"(?:[A-E](?:\s*[+＋]\s*[A-E])*|合唱?|(?:{_MEMBER_ALT})[A-Za-z]*)\s*[:：]\s*"
)
_CREDIT_HINT_RE = re.compile(
    r"作词|作曲|编曲|制作|监制|混音|母带|和声|合声|录音|配唱|吉他|贝斯|鼓|弦乐|钢琴|出品|发行|统筹|企划|"
    r"版权|未经|翻唱|演唱者|人声|音频|编辑|工程|Studio|studio|Producer|Lyricist|Composer|Arrange|"
    r"Engineer|Mixing|Mastering|Recording|Vocal|Presenter|Supervisor|成员分词|笛|美术|音乐监制|项目"
)


def clean_lrc_lines(lrc_text: str, *, title: str = "") -> List[str]:
    """把 LRC 歌词清洗为纯演唱歌词行（去时间轴、制作人员名单、演唱者分段标注）."""
    out: List[str] = []
    for raw in html.unescape(lrc_text or "").splitlines():
        has_ts = bool(_LRC_TS_RE.search(raw))
        body = _LRC_TS_RE.sub("", raw).strip()
        if not has_ts and not body:
            continue
        if not body or _LRC_TAG_RE.match(body):
            continue
        body = body.replace("\u2f3c", "心").replace("\u2f00", "一").replace("\u2f6c", "目")
        body = body.replace("\u2f45", "方").replace("\u2f83", "手").replace("\u2f24", "大")
        body = body.replace("\u2f83", "手").replace("\u2f2a", "尢").replace("\u2fc3", "鸟")
        # 「歌名 - 歌手」标题行
        if " - " in body and (not title or body.split(" - ")[0].strip().lower() in title.lower()
                              or title.lower().startswith(body.split(" - ")[0].strip().lower())):
            continue
        body = _PART_LABEL_RE.sub("", body)
        # 去掉段首标注后仍含冒号 => 视为制作人员信息
        if re.search(r"[:：]", body):
            stripped = _INLINE_LABEL_RE.sub("", body)
            if re.search(r"[:：]", stripped) or _CREDIT_HINT_RE.search(body.split("：")[0].split(":")[0]):
                if _CREDIT_HINT_RE.search(body) or re.search(r"[:：]", stripped):
                    continue
            body = stripped
        if _CREDIT_HINT_RE.search(body) and not _CJK_RE.search(_CREDIT_HINT_RE.sub("", body)[:2] or "x"):
            continue
        if body.startswith(("【", "（版权", "(版权", "版权所有", "未经许可", "未经著作权")) or body in {"undefined", "A-SOUL", "JN Sound Team"}:
            continue
        if "@" in body and not _CJK_RE.search(body.split("@")[0][-1:] or ""):
            continue
        # 去掉括号/引号符号本身，但保留括号内的和声歌词
        body = re.sub(r"[()（）\[\]【】“”\"]", " ", body)
        body = re.sub(r"\s+", " ", body).strip(" -—~～·")
        if body:
            out.append(body)
    return out


def load_lyrics_library(path: Path = DEFAULT_LYRICS_PATH) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"version": 1, "songs": []}
    return json.loads(p.read_text(encoding="utf-8"))


def save_lyrics_library(data: Dict[str, Any], path: Path = DEFAULT_LYRICS_PATH) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- 网络抓取
def _http_client():
    import httpx

    return httpx.Client(timeout=20, follow_redirects=True)


def fetch_qq_lyric(mid: str, client=None) -> str:
    own = client is None
    client = client or _http_client()
    try:
        body = {
            "comm": {"ct": 24, "cv": 0},
            "req": {
                "module": "music.musichallSong.PlayLyricInfo",
                "method": "GetPlayLyricInfo",
                "param": {"songMID": mid, "songID": 0},
            },
        }
        data = client.post(_QQ_API, json=body, headers=_QQ_HEADERS).json()["req"].get("data") or {}
        raw = data.get("lyric") or ""
        if not raw:
            return ""
        try:
            return base64.b64decode(raw).decode("utf-8", "ignore")
        except Exception:
            return str(raw)
    finally:
        if own:
            client.close()


def fetch_netease_lyric(song_id: int, client=None) -> str:
    own = client is None
    client = client or _http_client()
    try:
        data = client.get(
            "https://music.163.com/api/song/lyric",
            params={"id": int(song_id), "lv": 1, "tv": -1},
            headers=_NE_HEADERS,
        ).json()
        return (data.get("lrc") or {}).get("lyric") or ""
    finally:
        if own:
            client.close()


def fetch_qq_song_meta(mid: str, client=None) -> Dict[str, Any]:
    own = client is None
    client = client or _http_client()
    try:
        body = {
            "comm": {"ct": 24, "cv": 0},
            "req": {"module": "music.pf_song_detail_svr", "method": "get_song_detail_yqq",
                    "param": {"song_mid": mid}},
        }
        info = (client.post(_QQ_API, json=body, headers=_QQ_HEADERS).json()["req"].get("data") or {}).get(
            "track_info"
        ) or {}
        return {
            "title": info.get("name") or "",
            "singers": [s.get("name", "") for s in info.get("singer") or []],
            "release_date": info.get("time_public") or "",
        }
    finally:
        if own:
            client.close()


def fetch_song_lines(song: Dict[str, Any], client=None) -> tuple[List[str], str]:
    """按 QQ 音乐 -> 网易云 顺序抓取并清洗歌词，返回 (lines, source)."""
    title = str(song.get("title") or "")
    mid = song.get("qqmusic_mid")
    nid = song.get("netease_id")
    if mid:
        lines = clean_lrc_lines(fetch_qq_lyric(str(mid), client), title=title)
        if len(lines) >= 6:
            return lines, f"qqmusic:{mid}"
    if nid:
        lines = clean_lrc_lines(fetch_netease_lyric(int(nid), client), title=title)
        if len(lines) >= 6:
            return lines, f"netease:{nid}"
    return [], ""


def update_lyrics_library(
    *,
    path: Path = DEFAULT_LYRICS_PATH,
    refresh: bool = False,
    titles: Optional[Iterable[str]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    data = load_lyrics_library(path)
    wanted = {t.strip().lower() for t in titles} if titles else None
    updated: List[str] = []
    failed: List[str] = []
    with _http_client() as client:
        for song in data.get("songs", []):
            title = str(song.get("title") or "")
            if wanted is not None and title.lower() not in wanted:
                continue
            if song.get("lines") and not refresh:
                continue
            if song.get("manual"):
                continue
            try:
                lines, src = fetch_song_lines(song, client)
            except Exception as exc:  # noqa: BLE001
                lines, src = [], ""
                if progress_cb:
                    progress_cb(f"[歌词] {title} 抓取失败: {exc}")
            if lines:
                song["lines"] = lines
                song["source"] = src
                updated.append(title)
                if progress_cb:
                    progress_cb(f"[歌词] {title}: {len(lines)} 行 ({src})")
            else:
                failed.append(title)
    if updated:
        save_lyrics_library(data, path)
    return {"updated": updated, "failed": failed, "total_songs": len(data.get("songs", []))}


def add_qq_song(
    mid: str,
    *,
    song_type: str,
    singers: Optional[List[str]] = None,
    title: Optional[str] = None,
    path: Path = DEFAULT_LYRICS_PATH,
) -> Dict[str, Any]:
    data = load_lyrics_library(path)
    for s in data.get("songs", []):
        if s.get("qqmusic_mid") == mid:
            return {"status": "exists", "title": s.get("title")}
    with _http_client() as client:
        meta = fetch_qq_song_meta(mid, client)
        song = {
            "title": title or meta.get("title") or mid,
            "type": song_type,
            "singers": singers or [_strip_member_suffix(x) for x in meta.get("singers", [])],
            "release_date": meta.get("release_date", ""),
            "qqmusic_mid": mid,
            "netease_id": None,
        }
        lines, src = fetch_song_lines(song, client)
    song["source"] = src
    song["lines"] = lines
    data.setdefault("songs", []).append(song)
    save_lyrics_library(data, path)
    return {"status": "added", "title": song["title"], "lines": len(lines), "source": src}


def _strip_member_suffix(name: str) -> str:
    for m in MEMBER_NAMES:
        if name.startswith(m):
            return m
    return name


def discover_new_songs(path: Path = DEFAULT_LYRICS_PATH) -> List[Dict[str, Any]]:
    """列出 QQ 音乐成员官方账号下有发行日期、但歌词库尚未收录的歌曲（需人工确认是否为原创曲）."""
    data = load_lyrics_library(path)
    known_mids = {s.get("qqmusic_mid") for s in data.get("songs", [])}
    known_mids |= {m for s in data.get("songs", []) for m in s.get("alt_qqmusic_mids", [])}
    known_titles = {_norm_title(s.get("title", "")) for s in data.get("songs", [])}
    found: Dict[str, Dict[str, Any]] = {}
    with _http_client() as client:
        for owner, singer_mid in QQ_OFFICIAL_SINGERS.items():
            body = {
                "comm": {"ct": 24, "cv": 0},
                "req": {"module": "musichall.song_list_server", "method": "GetSingerSongList",
                        "param": {"singerMid": singer_mid, "begin": 0, "num": 300, "order": 1}},
            }
            try:
                lst = (client.post(_QQ_API, json=body, headers=_QQ_HEADERS).json()["req"].get("data") or {}).get(
                    "songList"
                ) or []
            except Exception:  # noqa: BLE001
                continue
            for it in lst:
                si = it.get("songInfo") or {}
                date = si.get("time_public") or ""
                name = si.get("name") or ""
                if not date or date.startswith("0000") or "伴奏" in name or "翻唱" in (si.get("album") or {}).get("name", ""):
                    continue
                if si.get("mid") in known_mids or _norm_title(name) in known_titles:
                    continue
                found.setdefault(si.get("mid"), {
                    "qqmusic_mid": si.get("mid"),
                    "title": name,
                    "singers": [a.get("name") for a in si.get("singer") or []],
                    "album": (si.get("album") or {}).get("name", ""),
                    "release_date": date,
                    "found_under": owner,
                })
    return sorted(found.values(), key=lambda x: x["release_date"])


def _norm_title(t: str) -> str:
    return re.sub(r"[\s（）()!！·\-_]+", "", str(t or "")).lower()
