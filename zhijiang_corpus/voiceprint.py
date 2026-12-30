"""枝江数据库 · 声纹发言人识别引擎（CAM++ 192d + WeSpeaker CN-Celeb 256d 双模型融合）.

核心设计：
  1. 跨时期声线覆盖：基于 2021~2026 早/中/近期分层单播特征（v3_feats_*.npz）训练 448 维判别式分类头，
     解决成员早期与近期声线漂移及 3D 动捕麦 / 2D 桌面麦域差异；
  2. 历史在籍成员先验：按 pub_date 自动屏蔽未出道或不在籍成员（2023-10 前屏蔽心宜/思诺，
     2024-05 后默认屏蔽向晚；单播观影/反应回仅保留 [up_name] 对比拒识线，精准剥离电影/动画原声）；
  3. 句内滑窗检测：对 >=1.35s 的多人场字幕执行 0.95s 滑窗分析，自动识别「单人」「A+B（合唱/换人）」与「其他/原声」；
  4. 局部时间轴平滑：对夹在同一高置信发言人中间的 <0.9s 超短句做上下文纠偏；
  5. 生产者-消费者预取流水线 + 断点续跑：按分 P 事务性写入 subtitles.speaker_name / speaker_conf
     与 videos.voiceprint_status='ok'，用完即删临时音频，不占用 C 盘。
"""

from __future__ import annotations

import json
import os
import queue
import re
import struct
import tempfile
import threading
import time
import uuid
import warnings
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # 云端轻量检索环境无 numpy，仅在真正执行声纹推理/建库时需要
    np = None  # type: ignore[assignment]

from .asr_backfill import convert_to_16k_wav, register_windows_cuda_dlls
from .bilibili_client import BilibiliClient
from .config import AppConfig, PROJECT_ROOT
from .db import CorpusDB, MANUAL_SPEAKER_CONF_THRESHOLD, _parse_extra_meta
from .scene_tagger import classify_video_scene

ProgressCallback = Callable[[str], None]

VOICEPRINT_MEMBERS = ("嘉然", "贝拉", "乃琳", "向晚", "心宜", "思诺")
NON_MEMBER_LABEL = "其他/原声"
VOICEPRINT_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "voiceprint"
CAMP_MODEL_NAME = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
WESP_MODEL_NAME = "wespeaker_zh_cnceleb_resnet34_LM.onnx"
CAMP_FP16_MODEL_NAME = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.fp16.onnx"
WESP_FP16_MODEL_NAME = "wespeaker_zh_cnceleb_resnet34_LM.fp16.onnx"
BANK_FILE_NAME = "zhijiang_6members_v3.npz"

# GPU 批量分桶步长：16 帧 = 0.16 秒（2560 采样点），在不引入任何零填充失真的前提下将全片窗口聚合成少数定长 Batch
_BUCKET_STEP_SAMPLES = 2560
_MIN_SEG_SAMPLES = 7200      # 0.45s
_MIN_BUCKET_SAMPLES = 7680   # 0.48s = 48 frames
_MAX_BUCKET_SAMPLES = 64000  # 4.00s = 400 frames（4秒语音已完全满足声纹精度，杜绝超长句显存暴涨）
# 单播与 Phase2 回退粗粒度定长桶（仅 5 种固定帧长：80/120/180/260/360 帧），消除 23 桶碎片化与 cuDNN 反复搜参
_SOLO_BUCKET_SAMPLES = (12800, 19200, 28800, 41600, 57600)
# 单次 GPU 前向的总帧数预算（FP32 双模型 6144 帧，FP16 双模型 12288 帧；仅 CAM++ 单播模式 16384 / 24576 帧）
_MAX_GPU_FRAMES_PER_BATCH = 6144
_MAX_GPU_FRAMES_PER_BATCH_CAMP_ONLY = 16384
_MAX_GPU_FRAMES_PER_BATCH_FP16 = 12288
_MAX_GPU_FRAMES_PER_BATCH_CAMP_ONLY_FP16 = 24576
# 固定尾批档位，避免每场录播出现不同的余数 Batch 大小反复触发 cuDNN 卷积算法搜索
_FIXED_TAIL_BATCH_SIZES = (8, 16, 32, 64, 128, 256)
_SILENCE_RMS_SQ_INT16 = (0.004 * 32768.0) ** 2


def is_voiceprint_cuda_available() -> bool:
    """快速检测当前环境是否具备 ONNX Runtime CUDA GPU + Kaldi Fbank 推理条件."""
    try:
        register_windows_cuda_dlls()
        import kaldi_native_fbank  # noqa: F401
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _snap_audio_bounds(
    start_sec: float,
    end_sec: float,
    total_samples: int,
    sr: int,
    *,
    quantize_step: int = _BUCKET_STEP_SAMPLES,
    bucket_samples: Optional[Sequence[int]] = None,
) -> Tuple[int, int]:
    """将请求音频区间按中心对称对齐到固定帧桶长度，保证同桶样本精确等长且零填充."""
    if total_samples <= 0 or sr <= 0:
        return 0, 0
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(total_samples, int(round(end_sec * sr)))
    raw_len = i1 - i0
    if raw_len < int(0.45 * sr):
        return i0, i1
    if sr != 16000:
        return i0, i1

    if bucket_samples:
        target = int(min(bucket_samples, key=lambda b: abs(int(b) - raw_len)))
        if target > total_samples:
            smaller = [int(b) for b in bucket_samples if int(b) <= total_samples]
            if smaller:
                target = max(smaller)
            else:
                return 0, total_samples
    else:
        if quantize_step <= 0:
            return i0, i1
        target = int(round(raw_len / quantize_step)) * quantize_step
        target = max(_MIN_BUCKET_SAMPLES, min(_MAX_BUCKET_SAMPLES, target))
        if target > total_samples:
            return 0, total_samples

    center = (i0 + i1) // 2
    s = center - target // 2
    e = s + target
    if s < 0:
        s = 0
        e = target
    elif e > total_samples:
        e = total_samples
        s = total_samples - target
    return s, e

WATCH_ALONG_KEYWORDS = (
    "影厅",
    "电影",
    "放映",
    "一起看",
    "看剧",
    "看番",
    "追番",
    "反应",
    "电台",
)


def _l2_norm(arr: np.ndarray) -> np.ndarray:
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)


_MEMBER_TITLE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "嘉然": ("嘉然", "然然", "然比", "小嘉然", "diana"),
    "贝拉": ("贝拉", "拉姐", "小贝拉", "bella"),
    "乃琳": ("乃琳", "乃宝", "奶琳", "eileen"),
    "向晚": ("向晚", "晚晚", "小向晚", "晚比", "ava"),
    "心宜": ("心宜", "宜宝", "小宜"),
    "思诺": ("思诺", "小诺", "snow"),
}


def parse_voiceprint_candidates(
    raw: Any,
    *,
    strict: bool = False,
) -> List[str]:
    """解析并校验声纹候选成员列表（支持逗号/加号/空格分隔字符串或字符串序列）."""
    if raw is None:
        return []
    tokens: List[str] = []
    if isinstance(raw, str):
        tokens = [t.strip() for t in re.split(r"[,，+/、\s]+", raw) if t.strip()]
    elif isinstance(raw, (list, tuple, set)):
        for item in raw:
            for t in re.split(r"[,，+/、\s]+", str(item or "")):
                if t.strip():
                    tokens.append(t.strip())
    else:
        if strict:
            raise ValueError(f"无效的候选成员参数类型: {type(raw).__name__}")
        return []

    out: List[str] = []
    for tok in tokens:
        if tok not in VOICEPRINT_MEMBERS:
            if strict:
                raise ValueError(
                    f"无效的声纹候选成员 {tok!r}，可选值：{', '.join(VOICEPRINT_MEMBERS)}"
                )
            continue
        if tok not in out:
            out.append(tok)
    return out


def extract_extra_meta_candidates(extra_meta: Any) -> List[str]:
    """从 videos.extra_meta 中读取已记忆的手动声纹候选成员列表."""
    if not extra_meta:
        return []
    meta = extra_meta if isinstance(extra_meta, dict) else _parse_extra_meta(extra_meta)
    return parse_voiceprint_candidates(meta.get("voiceprint_candidates"), strict=False)


_ASOUL_GROUP_MEMBERS = ("嘉然", "贝拉", "乃琳", "向晚")
_XS_GROUP_MEMBERS = ("心宜", "思诺")
_CROSS_GROUP_TITLE_RE = re.compile(
    r"(?:枝江综艺|全员|大联欢|枝江春节|枝江跨年|枝江！我们来啦|音乐茶话会|老板，我要去上班|偶像运动会)",
    re.IGNORECASE,
)
_DUO_CP_TITLE_HINTS: Tuple[Tuple[Tuple[str, ...], Tuple[str, str]], ...] = (
    (("琳嘉", "嘉琳", "乃嘉", "嘉乃", "然琳", "琳然"), ("嘉然", "乃琳")),
    (("嘉贝", "贝嘉", "然贝", "贝然", "拉然", "然拉"), ("嘉然", "贝拉")),
    (("乃贝", "贝乃", "拉琳", "琳拉"), ("贝拉", "乃琳")),
    (("嘉晚", "晚嘉", "嘉晚饭"), ("嘉然", "向晚")),
    (("晚贝", "贝晚"), ("向晚", "贝拉")),
    (("晚琳", "琳晚", "晚乃"), ("向晚", "乃琳")),
    (("小心思", "心诺", "宜诺", "诺宜"), ("心宜", "思诺")),
)


def active_candidates_for_video(
    *,
    up_name: str,
    pub_date: str,
    scene_type: str,
    title: str = "",
    candidates: Optional[Sequence[str]] = None,
    extra_meta: Any = None,
) -> List[str]:
    """根据显式候选名单、场次类型、发布日期、团别边界与标题先验确定本场合法候选发言人集合."""
    explicit = parse_voiceprint_candidates(candidates, strict=False)
    if explicit:
        return explicit

    saved = extract_extra_meta_candidates(extra_meta)
    if saved:
        return saved

    if scene_type == "solo":
        return [up_name] if up_name in VOICEPRINT_MEMBERS else list(VOICEPRINT_MEMBERS)

    d = (pub_date or "")[:10]
    t = title or ""
    t_lower = t.lower()
    mentioned_in_title = [
        m
        for m in VOICEPRINT_MEMBERS
        if any(alias in t_lower for alias in _MEMBER_TITLE_ALIASES.get(m, (m,)))
    ]
    mentioned_others = [m for m in mentioned_in_title if m != up_name]
    is_cross_group = bool(_CROSS_GROUP_TITLE_RE.search(t))

    # 1) 双播场次：优先通过标题点名或常见 CP 简称精准缩窄至 2 人
    if scene_type == "duo" and up_name in VOICEPRINT_MEMBERS:
        if len(mentioned_others) == 1:
            return [up_name, mentioned_others[0]]
        for hints, pair in _DUO_CP_TITLE_HINTS:
            if up_name in pair and any(h in t for h in hints):
                return [up_name, pair[1] if pair[0] == up_name else pair[0]]
        if up_name in _XS_GROUP_MEMBERS and not mentioned_others:
            return ["心宜", "思诺"]

    # 2) 心宜 / 思诺场次：默认严格限定在 ["心宜", "思诺"] 内，
    #    仅当标题明确提及 A-SOUL 成员或枝江全员综艺时才开放 A-SOUL 候选，根除跨团声纹串台！
    if up_name in _XS_GROUP_MEMBERS:
        has_asoul_in_title = any(m in _ASOUL_GROUP_MEMBERS for m in mentioned_in_title)
        if not is_cross_group and not has_asoul_in_title:
            return ["心宜", "思诺"]

    # 3) A-SOUL 成员场次：默认严格限定在 A-SOUL 成员内，
    #    仅当标题明确提及心宜/思诺/小心思或枝江全员综艺时才加入心宜/思诺，根除 3 人团播误标心宜/思诺！
    if up_name in (*_ASOUL_GROUP_MEMBERS, "A-SOUL"):
        asoul_cands = ["嘉然", "贝拉", "乃琳"]
        if (not d or d <= "2024-04-30") or "向晚" in mentioned_in_title:
            asoul_cands.append("向晚")
        has_xs_in_title = (
            any(m in _XS_GROUP_MEMBERS for m in mentioned_in_title)
            or "小心思" in t
        )
        if d >= "2023-10-10" and (is_cross_group or has_xs_in_title):
            asoul_cands.extend(["心宜", "思诺"])
        if up_name in VOICEPRINT_MEMBERS and up_name not in asoul_cands:
            asoul_cands.append(up_name)
        return asoul_cands

    if not d:
        cands = list(VOICEPRINT_MEMBERS)
    else:
        cands = ["嘉然", "贝拉", "乃琳"]
        if d <= "2024-04-30" or "向晚" in mentioned_in_title:
            cands.append("向晚")
        if d >= "2023-10-10":
            cands.extend(["心宜", "思诺"])

    if up_name in VOICEPRINT_MEMBERS and up_name not in cands:
        cands.append(up_name)
    return cands


def fit_calibrated_classifier(
    X_camp: np.ndarray,
    X_wesp: np.ndarray,
    y: np.ndarray,
    *,
    w_camp: float = 0.75,
    w_wesp: float = 0.25,
    l2: float = 5e-4,
    steps: int = 1200,
    lr: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """训练 448 维校准版多分类 Softmax 判别头（保证单人概率锐利、重叠界限清晰）."""
    X = _l2_norm(np.hstack([w_camp * X_camp, w_wesp * X_wesp])).astype(np.float64)
    n, f = X.shape
    k = len(VOICEPRINT_MEMBERS)
    W = np.zeros((f, k), dtype=np.float64)
    b = np.zeros(k, dtype=np.float64)
    Y = np.eye(k, dtype=np.float64)[y]
    for ep in range(steps):
        lg = X @ W + b
        lg -= lg.max(axis=1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(axis=1, keepdims=True)
        df = (p - Y) / n
        step = lr / (1.0 + 0.001 * ep)
        W -= step * (X.T @ df + l2 * W)
        b -= step * df.sum(axis=0)
    return W.astype(np.float32), b.astype(np.float32)


def build_voiceprint_bank_from_cache(
    cache_dir: Path = VOICEPRINT_CACHE_DIR,
) -> Dict[str, Any]:
    """从已提取的 2021~2026 跨时期特征缓存 (v3_feats_*.npz) 编译正式 6 人声纹模型包."""
    tr_c_list: List[np.ndarray] = []
    tr_w_list: List[np.ndarray] = []
    y_list: List[int] = []
    per_member: Dict[str, int] = {}

    for idx, up in enumerate(VOICEPRINT_MEMBERS):
        f = cache_dir / f"v3_feats_{up}.npz"
        if not f.exists():
            raise FileNotFoundError(
                f"缺少 {up} 的跨时期特征缓存文件 {f}，请先执行特征采集。"
            )
        z = np.load(f, allow_pickle=True)
        c_arr = np.asarray(z["tr_camp"], dtype=np.float32)
        w_arr = np.asarray(z["tr_wesp"], dtype=np.float32)
        tr_c_list.append(c_arr)
        tr_w_list.append(w_arr)
        y_list.extend([idx] * len(c_arr))
        per_member[up] = len(c_arr)

    X_camp = _l2_norm(np.vstack(tr_c_list))
    X_wesp = _l2_norm(np.vstack(tr_w_list))
    y = np.asarray(y_list, dtype=np.int64)
    W, b = fit_calibrated_classifier(X_camp, X_wesp, y)

    out_path = cache_dir / BANK_FILE_NAME
    np.savez(
        out_path,
        members=np.asarray(VOICEPRINT_MEMBERS),
        W=W,
        b=b,
        X_camp=X_camp,
        y=y,
        w_camp=np.float32(0.75),
        w_wesp=np.float32(0.25),
    )
    return {
        "bank_path": str(out_path),
        "total_samples": int(len(y)),
        "per_member": per_member,
        "feature_dim": int(W.shape[0]),
    }


def load_wav_float32(wav_path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    return samples, sr


def _find_wav_pcm_data_offset(wav_path: Path) -> Optional[Tuple[int, int]]:
    """解析标准 RIFF/WAVE 文件头，返回 PCM `data` 块的 (offset, size_bytes)，失败返回 None."""
    try:
        with open(wav_path, "rb") as fp:
            header = fp.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return None
            while True:
                chunk_hdr = fp.read(8)
                if len(chunk_hdr) < 8:
                    return None
                chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
                if chunk_id == b"data":
                    return fp.tell(), int(chunk_size)
                fp.seek(chunk_size + (chunk_size & 1), os.SEEK_CUR)
    except OSError:
        return None


def _ensure_fp16_onnx(src_path: Path, dst_path: Path) -> Optional[Path]:
    """确保存在与 FP32 源模型同步的 FP16 ONNX 缓存（原子落盘，多进程并发安全）."""
    try:
        if (
            dst_path.exists()
            and dst_path.stat().st_size > 1_000_000
            and dst_path.stat().st_mtime >= src_path.stat().st_mtime
        ):
            return dst_path
    except OSError:
        pass

    try:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = onnx.load(str(src_path))
            model_fp16 = convert_float_to_float16(
                model,
                keep_io_types=True,
                disable_shape_infer=False,
            )
        tmp_path = dst_path.with_name(f"{dst_path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            onnx.save(model_fp16, str(tmp_path))
            os.replace(str(tmp_path), str(dst_path))
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return dst_path if dst_path.exists() else None
    except Exception:
        return None


class _GpuKaldiFbank:
    """与 kaldi_native_fbank 位级等价（mean_abs_diff < 3e-6）的 PyTorch GPU 批量 80 维 Fbank 提取器."""

    def __init__(self, sr: int = 16000) -> None:
        import torch
        import torchaudio

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA 不可用")

        self._torch = torch
        self.sr = int(sr)
        self.frame_len = 400
        self.frame_shift = 160
        self.n_fft = 512
        self.preemph = 0.97
        mel_energies, _ = torchaudio.compliance.kaldi.get_mel_banks(
            num_bins=80,
            window_length_padded=self.n_fft,
            sample_freq=float(sr),
            low_freq=20.0,
            high_freq=-400.0,
            vtln_low=100.0,
            vtln_high=-500.0,
            vtln_warp_factor=1.0,
        )
        mel_energies = torch.nn.functional.pad(mel_energies, (0, 1), mode="constant", value=0.0)
        self.mel_fb_t = mel_energies.T.contiguous().to("cuda", dtype=torch.float32)
        self.window = (
            torch.hann_window(self.frame_len, periodic=False, dtype=torch.float32)
            .pow(0.85)
            .to("cuda")
        )
        self.eps = float(torch.finfo(torch.float32).eps)
        self._idx_cache: Dict[int, Any] = {}

    def _get_reflect_indices(self, length: int) -> Tuple[Any, int]:
        cached = self._idx_cache.get(length)
        if cached is not None:
            return cached
        torch = self._torch
        num_frames = (length + self.frame_shift // 2) // self.frame_shift
        pad_left = self.frame_len // 2 - self.frame_shift // 2
        last_end = (
            (num_frames - 1) * self.frame_shift
            + self.frame_shift // 2
            + (self.frame_len - self.frame_len // 2)
        )
        pad_right = max(0, last_end - length)
        idx = torch.arange(-pad_left, length + pad_right, device="cuda", dtype=torch.long)
        idx = torch.where(idx < 0, -idx - 1, idx)
        idx = torch.where(idx >= length, 2 * length - 1 - idx, idx)
        idx = idx.clamp_(0, max(0, length - 1))
        if len(self._idx_cache) > 64:
            self._idx_cache.clear()
        self._idx_cache[length] = (idx, num_frames)
        return idx, num_frames

    def compute_batch(
        self,
        wavs_scaled_gpu: Any,
        *,
        need_wesp: bool = True,
    ) -> Optional[Tuple[Any, Optional[Any]]]:
        """输入 CUDA float32 (B, L)（int16 量纲，即 float32*32768），返回 (fc, fw) CUDA 连续张量."""
        torch = self._torch
        length = int(wavs_scaled_gpu.shape[1])
        idx, num_frames = self._get_reflect_indices(length)
        if num_frames < 10:
            return None
        with torch.no_grad():
            padded = wavs_scaled_gpu.index_select(1, idx)
            frames = padded.unfold(1, self.frame_len, self.frame_shift)[:, :num_frames, :]
            frames = frames - frames.mean(dim=-1, keepdim=True)
            prev = torch.cat([frames[:, :, :1], frames[:, :, :-1]], dim=-1)
            frames = (frames - self.preemph * prev) * self.window
            spec = torch.fft.rfft(frames, n=self.n_fft)
            power = spec.real.square() + spec.imag.square()
            mel = torch.matmul(power, self.mel_fb_t).clamp_(min=self.eps)
            fw = torch.log(mel).contiguous()
            fc = (fw - fw.mean(dim=1, keepdim=True)).contiguous()
        return fc, (fw if need_wesp else None)


class WavSliceReader:
    """零常驻内存的流式 WAV 按区间切片读取器（优先只读 memmap 零 seek 批量读取，兼容任意 WAV 回退）."""

    def __init__(self, wav_path: Path):
        self.wav_path = wav_path
        self._wf: Optional[wave.Wave_read] = None
        self._mm: Optional[np.memmap] = None
        self.sr: int = 16000
        self.nch: int = 1
        self.total_samples: int = 0

    def __enter__(self) -> "WavSliceReader":
        wf = wave.open(str(self.wav_path), "rb")
        self.sr = wf.getframerate()
        self.nch = wf.getnchannels()
        self.total_samples = wf.getnframes()
        sampwidth = wf.getsampwidth()
        if np is not None and self.nch == 1 and sampwidth == 2 and self.total_samples > 0:
            info = _find_wav_pcm_data_offset(self.wav_path)
            if info is not None:
                data_offset, data_bytes = info
                if data_bytes >= self.total_samples * 2:
                    try:
                        mm = np.memmap(
                            str(self.wav_path),
                            dtype="<i2",
                            mode="r",
                            offset=data_offset,
                            shape=(self.total_samples,),
                        )
                        self._mm = mm
                        wf.close()
                        self._wf = None
                        return self
                    except Exception:
                        self._mm = None
        self._wf = wf
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._mm is not None:
            mm = self._mm
            self._mm = None
            try:
                inner = getattr(mm, "_mmap", None)
                if inner is not None:
                    inner.close()
            except Exception:
                pass
        if self._wf is not None:
            try:
                self._wf.close()
            finally:
                self._wf = None

    @property
    def supports_int16_batch(self) -> bool:
        return self._mm is not None

    def read_int16_batch(self, spans: Sequence[Tuple[int, int]], length: int) -> np.ndarray:
        """从只读 memmap 零拷贝批量采集等长 int16 窗口 (M, length)，消除上万次 seek 与浮点除法."""
        assert self._mm is not None
        out = np.empty((len(spans), length), dtype=np.int16)
        mm = self._mm
        total = self.total_samples
        for row_i, (i0, i1) in enumerate(spans):
            s = max(0, min(total, int(i0)))
            e = max(s, min(total, int(i1)))
            n = e - s
            if n == length:
                out[row_i] = mm[s:e]
            elif n > length:
                out[row_i] = mm[s : s + length]
            else:
                out[row_i, :n] = mm[s:e]
                if n < length:
                    out[row_i, n:] = 0
        return out

    def read_float32(self, i0: int, i1: int) -> np.ndarray:
        s = max(0, min(self.total_samples, int(i0)))
        e = max(s, min(self.total_samples, int(i1)))
        n = e - s
        if n <= 0:
            return np.empty(0, dtype=np.float32)
        if self._mm is not None:
            return self._mm[s:e].astype(np.float32) / 32768.0
        assert self._wf is not None
        self._wf.setpos(s)
        raw = self._wf.readframes(n)
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if self.nch > 1:
            arr = arr.reshape(-1, self.nch).mean(axis=1)
        return arr


class VoiceprintEngine:
    """正式版双模型声纹识别器（支持 CUDA GPU FP16 + GPU 批量 Fbank + IOBinding 零拷贝推理 + CPU 自动回退）."""

    def __init__(
        self,
        *,
        cache_dir: Path = VOICEPRINT_CACHE_DIR,
        device: str = "auto",
        batch_size: int = 128,
        num_threads: int = 4,
        reject_cos_th: float = 0.36,
        use_fp16: bool = True,
    ):
        camp_path = cache_dir / CAMP_MODEL_NAME
        wesp_path = cache_dir / WESP_MODEL_NAME
        bank_path = cache_dir / BANK_FILE_NAME
        if not camp_path.exists() or not wesp_path.exists():
            raise FileNotFoundError(
                f"缺少声纹 ONNX 模型文件，请确认 {camp_path.name} 与 {wesp_path.name} 位于 {cache_dir}"
            )
        if not bank_path.exists():
            build_voiceprint_bank_from_cache(cache_dir)

        z = np.load(bank_path, allow_pickle=True)
        self.members: Tuple[str, ...] = tuple(str(x) for x in z["members"])
        self.idx_map: Dict[str, int] = {m: i for i, m in enumerate(self.members)}
        self.W: np.ndarray = np.asarray(z["W"], dtype=np.float32)
        self.b: np.ndarray = np.asarray(z["b"], dtype=np.float32)
        self.X_camp: np.ndarray = np.asarray(z["X_camp"], dtype=np.float32)
        self.y: np.ndarray = np.asarray(z["y"], dtype=np.int64)
        self.w_camp: float = float(z["w_camp"])
        self.w_wesp: float = float(z["w_wesp"])
        self.reject_cos_th: float = reject_cos_th
        self.batch_size: int = max(4, int(batch_size))

        self._camp_by_cls: Dict[int, np.ndarray] = {
            i: self.X_camp[self.y == i] for i in range(len(self.members))
        }

        self.device: str = "cpu"
        self.fp16: bool = False
        self.backend: str = "sherpa-onnx (CPU)"
        self._ort_camp = None
        self._ort_wesp = None
        self._ort_camp_in: str = "x"
        self._ort_wesp_in: str = "feats"
        self._ort_camp_out: str = "embedding"
        self._ort_wesp_out: str = "embs"
        self._camp_dim: int = 192
        self._wesp_dim: int = 256
        self._gpu_fbank: Optional[_GpuKaldiFbank] = None
        self._torch = None
        self._knf = None
        self._fbank_opts = None
        self._ex_camp = None
        self._ex_wesp = None

        want = (device or "auto").strip().lower()
        if want in ("auto", "cuda"):
            if self._try_init_cuda(camp_path, wesp_path, cache_dir=cache_dir, use_fp16=use_fp16):
                return
            if want == "cuda":
                raise RuntimeError(
                    "已指定 CUDA GPU 加速但未能初始化 ONNX Runtime CUDAExecutionProvider，"
                    "请检查 onnxruntime-gpu、kaldi-native-fbank 及 CUDA 12 运行库。"
                )

        self._init_cpu_sherpa(camp_path, wesp_path, num_threads=num_threads)

    def _try_init_cuda(
        self,
        camp_path: Path,
        wesp_path: Path,
        *,
        cache_dir: Optional[Path] = None,
        use_fp16: bool = True,
    ) -> bool:
        try:
            os.environ.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
            register_windows_cuda_dlls()
            import kaldi_native_fbank as knf
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass

            if "CUDAExecutionProvider" not in ort.get_available_providers():
                return False

            def _build_sessions(c_path: Path, w_path: Path) -> Tuple[Any, Any]:
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so.log_severity_level = 3
                cuda_opts = {
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kSameAsRequested",
                    "gpu_mem_limit": str(int(1.5 * 1024 * 1024 * 1024)),
                }
                providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
                sc = ort.InferenceSession(str(c_path), sess_options=so, providers=providers)
                sw = ort.InferenceSession(str(w_path), sess_options=so, providers=providers)
                return sc, sw

            s_camp = None
            s_wesp = None
            loaded_fp16 = False
            if use_fp16:
                c_dir = cache_dir or camp_path.parent
                c_fp16 = _ensure_fp16_onnx(camp_path, c_dir / CAMP_FP16_MODEL_NAME)
                w_fp16 = _ensure_fp16_onnx(wesp_path, c_dir / WESP_FP16_MODEL_NAME)
                if c_fp16 is not None and w_fp16 is not None:
                    try:
                        sc_try, sw_try = _build_sessions(c_fp16, w_fp16)
                        if (
                            "CUDAExecutionProvider" in sc_try.get_providers()
                            and "CUDAExecutionProvider" in sw_try.get_providers()
                        ):
                            # 轻量数值自检，确保 FP16 前向无 NaN/Inf
                            dummy = np.zeros((1, 96, 80), dtype=np.float32)
                            yc_chk = sc_try.run(None, {sc_try.get_inputs()[0].name: dummy})[0]
                            yw_chk = sw_try.run(None, {sw_try.get_inputs()[0].name: dummy})[0]
                            if np.isfinite(yc_chk).all() and np.isfinite(yw_chk).all():
                                s_camp, s_wesp = sc_try, sw_try
                                loaded_fp16 = True
                    except Exception:
                        s_camp = None
                        s_wesp = None

            if s_camp is None or s_wesp is None:
                s_camp, s_wesp = _build_sessions(camp_path, wesp_path)
                loaded_fp16 = False

            if (
                "CUDAExecutionProvider" not in s_camp.get_providers()
                or "CUDAExecutionProvider" not in s_wesp.get_providers()
            ):
                return False

            opts = knf.FbankOptions()
            opts.frame_opts.dither = 0.0
            opts.frame_opts.samp_freq = 16000.0
            opts.frame_opts.snip_edges = False
            opts.frame_opts.window_type = "povey"
            opts.mel_opts.num_bins = 80
            opts.mel_opts.low_freq = 20.0
            opts.mel_opts.high_freq = -400.0

            gpu_fb: Optional[_GpuKaldiFbank] = None
            torch_mod = None
            try:
                gpu_fb = _GpuKaldiFbank(sr=16000)
                torch_mod = gpu_fb._torch
            except Exception:
                gpu_fb = None
                torch_mod = None

            self._ort_camp = s_camp
            self._ort_wesp = s_wesp
            self._ort_camp_in = s_camp.get_inputs()[0].name
            self._ort_wesp_in = s_wesp.get_inputs()[0].name
            self._ort_camp_out = s_camp.get_outputs()[0].name
            self._ort_wesp_out = s_wesp.get_outputs()[0].name
            c_shape = s_camp.get_outputs()[0].shape
            w_shape = s_wesp.get_outputs()[0].shape
            self._camp_dim = int(c_shape[-1]) if c_shape and isinstance(c_shape[-1], int) else 192
            self._wesp_dim = int(w_shape[-1]) if w_shape and isinstance(w_shape[-1], int) else 256
            self._gpu_fbank = gpu_fb
            self._torch = torch_mod
            self._knf = knf
            self._fbank_opts = opts
            self.device = "cuda"
            self.fp16 = loaded_fp16
            prec_tag = "FP16" if loaded_fp16 else "FP32"
            fb_tag = "GPU-Fbank+IOBinding" if gpu_fb is not None else "CPU-Fbank"
            self.backend = f"onnxruntime-gpu (CUDA {prec_tag}, {fb_tag}, batch={self.batch_size})"
            return True
        except Exception:
            return False

    def _init_cpu_sherpa(self, camp_path: Path, wesp_path: Path, *, num_threads: int) -> None:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "未安装 sherpa-onnx，请先执行 .\\.venv\\Scripts\\python.exe -m pip install sherpa-onnx"
            ) from exc
        self._ex_camp = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(camp_path),
                num_threads=max(1, int(num_threads)),
                provider="cpu",
            )
        )
        self._ex_wesp = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(wesp_path),
                num_threads=max(1, int(num_threads)),
                provider="cpu",
            )
        )
        self.device = "cpu"
        self.backend = f"sherpa-onnx (CPU, threads={max(1, int(num_threads))})"

    def _compute_fbank_pair(
        self,
        seg: np.ndarray,
        sr: int,
        *,
        need_wesp: bool = True,
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """提取与 sherpa-onnx 位级对齐的 80 维 Kaldi Fbank（cos >= 0.9999）."""
        assert self._knf is not None and self._fbank_opts is not None
        opts = self._fbank_opts
        if sr != 16000:
            opts = self._knf.FbankOptions()
            opts.frame_opts.dither = 0.0
            opts.frame_opts.samp_freq = float(sr)
            opts.frame_opts.snip_edges = False
            opts.frame_opts.window_type = "povey"
            opts.mel_opts.num_bins = 80
            opts.mel_opts.low_freq = 20.0
            opts.mel_opts.high_freq = -400.0
        fb = self._knf.OnlineFbank(opts)
        fb.accept_waveform(sr, (seg * 32768.0).tolist())
        fb.input_finished()
        n_frames = fb.num_frames_ready
        if n_frames < 10:
            return None
        fw = np.stack([fb.get_frame(i) for i in range(n_frames)], axis=0).astype(np.float32)
        fc = fw - fw.mean(axis=0, keepdims=True)
        return fc, (fw if need_wesp else None)

    def _extract_pair_cpu(
        self,
        seg: np.ndarray,
        sr: int,
        *,
        need_wesp: bool = True,
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        if len(seg) < int(0.45 * sr):
            return None
        if float(np.sqrt(np.mean(seg * seg) + 1e-12)) < 0.004:
            return None
        seg_list = seg.tolist()

        extractors = (self._ex_camp, self._ex_wesp) if need_wesp else (self._ex_camp,)
        vecs: List[np.ndarray] = []
        for ex in extractors:
            assert ex is not None
            st = ex.create_stream()
            st.accept_waveform(sr, seg_list)
            st.input_finished()
            if not ex.is_ready(st):
                return None
            v = np.asarray(ex.compute(st), dtype=np.float32)
            nrm = float(np.linalg.norm(v))
            if nrm <= 1e-8:
                return None
            vecs.append(v / nrm)

        vc = vecs[0]
        if not need_wesp:
            return vc, None
        vw = vecs[1]
        vj = _l2_norm(np.concatenate([self.w_camp * vc, self.w_wesp * vw]).astype(np.float32))
        return vc, vj

    def _extract_pair(self, seg: np.ndarray, sr: int) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        if self.device == "cuda":
            return self.extract_pairs_batch([seg], sr)[0]
        return self._extract_pair_cpu(seg, sr)

    def _run_gpu_chunk(
        self,
        chunk: List[Tuple[int, np.ndarray, Optional[np.ndarray]]],
        out: List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]],
        *,
        need_wesp: bool = True,
        pad_to: Optional[int] = None,
    ) -> None:
        """执行单个等长 GPU Batch 前向，若极端情况触发显存不足自动折半重试."""
        assert self._ort_camp is not None
        if need_wesp:
            assert self._ort_wesp is not None
        if not chunk:
            return
        real_n = len(chunk)
        run_items = chunk
        if pad_to is not None and pad_to > real_n:
            run_items = [*chunk, *([chunk[-1]] * (pad_to - real_n))]
        try:
            batch_c = np.stack([it[1] for it in run_items], axis=0)
            raw_c = np.asarray(
                self._ort_camp.run(None, {self._ort_camp_in: batch_c})[0][:real_n],
                dtype=np.float32,
            )
            raw_w: Optional[np.ndarray] = None
            if need_wesp:
                assert self._ort_wesp is not None
                batch_w = np.stack([it[2] for it in run_items], axis=0)  # type: ignore[arg-type]
                raw_w = np.asarray(
                    self._ort_wesp.run(None, {self._ort_wesp_in: batch_w})[0][:real_n],
                    dtype=np.float32,
                )
        except Exception as exc:
            msg = str(exc)
            if real_n > 1 and ("BFCArena" in msg or "AllocateRaw" in msg or "out of memory" in msg.lower()):
                mid = real_n // 2
                self._run_gpu_chunk(chunk[:mid], out, need_wesp=need_wesp)
                self._run_gpu_chunk(chunk[mid:], out, need_wesp=need_wesp)
                return
            raise

        norms_c = np.linalg.norm(raw_c, axis=-1, keepdims=True)
        vcs = raw_c / np.maximum(norms_c, 1e-8)
        if not need_wesp or raw_w is None:
            for local_i, (orig_idx, _, _) in enumerate(chunk):
                if float(norms_c[local_i, 0]) <= 1e-8:
                    continue
                out[orig_idx] = (vcs[local_i], None)
            return

        norms_w = np.linalg.norm(raw_w, axis=-1, keepdims=True)
        vws = raw_w / np.maximum(norms_w, 1e-8)
        vjs = _l2_norm(
            np.concatenate([self.w_camp * vcs, self.w_wesp * vws], axis=-1).astype(np.float32)
        )
        for local_i, (orig_idx, _, _) in enumerate(chunk):
            if float(norms_c[local_i, 0]) <= 1e-8 or float(norms_w[local_i, 0]) <= 1e-8:
                continue
            out[orig_idx] = (vcs[local_i], vjs[local_i])

    def _frame_budget(self, *, need_wesp: bool) -> int:
        if getattr(self, "fp16", False):
            return (
                _MAX_GPU_FRAMES_PER_BATCH_FP16
                if need_wesp
                else _MAX_GPU_FRAMES_PER_BATCH_CAMP_ONLY_FP16
            )
        return (
            _MAX_GPU_FRAMES_PER_BATCH if need_wesp else _MAX_GPU_FRAMES_PER_BATCH_CAMP_ONLY
        )

    @staticmethod
    def _pick_tail_pad(n_items: int, eff_bs: int) -> Optional[int]:
        if n_items >= eff_bs:
            return None
        for cand_bs in _FIXED_TAIL_BATCH_SIZES:
            if cand_bs >= n_items:
                return min(eff_bs, cand_bs)
        return eff_bs

    def _store_embedding_outputs(
        self,
        orig_indices: Sequence[int],
        raw_c: np.ndarray,
        raw_w: Optional[np.ndarray],
        out: List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]],
        *,
        need_wesp: bool,
    ) -> None:
        raw_c32 = np.asarray(raw_c, dtype=np.float32)
        norms_c = np.linalg.norm(raw_c32, axis=-1, keepdims=True)
        safe_norms_c = np.where(np.isfinite(norms_c) & (norms_c > 1e-8), norms_c, 1.0)
        vcs = np.where(np.isfinite(raw_c32), raw_c32 / safe_norms_c, 0.0)
        if not need_wesp or raw_w is None:
            for local_i, orig_idx in enumerate(orig_indices):
                nc = float(norms_c[local_i, 0])
                if not np.isfinite(nc) or nc <= 1e-8 or not np.all(np.isfinite(vcs[local_i])):
                    continue
                out[orig_idx] = (vcs[local_i], None)
            return

        raw_w32 = np.asarray(raw_w, dtype=np.float32)
        norms_w = np.linalg.norm(raw_w32, axis=-1, keepdims=True)
        safe_norms_w = np.where(np.isfinite(norms_w) & (norms_w > 1e-8), norms_w, 1.0)
        vws = np.where(np.isfinite(raw_w32), raw_w32 / safe_norms_w, 0.0)
        vjs = _l2_norm(
            np.concatenate([self.w_camp * vcs, self.w_wesp * vws], axis=-1).astype(np.float32)
        )
        for local_i, orig_idx in enumerate(orig_indices):
            nc = float(norms_c[local_i, 0])
            nw = float(norms_w[local_i, 0])
            if (
                not np.isfinite(nc)
                or nc <= 1e-8
                or not np.isfinite(nw)
                or nw <= 1e-8
                or not np.all(np.isfinite(vjs[local_i]))
            ):
                continue
            out[orig_idx] = (vcs[local_i], vjs[local_i])

    def _run_gpu_tensors_iobinding(
        self,
        fc_batch: Any,
        fw_batch: Optional[Any],
        orig_indices: Sequence[int],
        out: List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]],
        *,
        need_wesp: bool = True,
        pad_to: Optional[int] = None,
    ) -> None:
        """零拷贝 ORT IOBinding 前向：直接将显存内 GPU Fbank 张量喂给 CAM++ & WeSpeaker."""
        assert self._ort_camp is not None and self._torch is not None
        if need_wesp:
            assert self._ort_wesp is not None and fw_batch is not None
        real_n = len(orig_indices)
        if real_n <= 0:
            return

        torch = self._torch
        run_n = pad_to if (pad_to is not None and pad_to > real_n) else real_n
        if run_n > real_n:
            extra = run_n - real_n
            in_c = torch.cat([fc_batch, fc_batch[-1:].expand(extra, -1, -1)], dim=0).contiguous()
            in_w = (
                torch.cat([fw_batch, fw_batch[-1:].expand(extra, -1, -1)], dim=0).contiguous()
                if need_wesp and fw_batch is not None
                else None
            )
        else:
            in_c = fc_batch.contiguous()
            in_w = fw_batch.contiguous() if (need_wesp and fw_batch is not None) else None

        try:
            y_c = torch.empty((run_n, self._camp_dim), device="cuda", dtype=torch.float32)
            io_c = self._ort_camp.io_binding()
            io_c.bind_input(
                self._ort_camp_in, "cuda", 0, np.float32, list(in_c.shape), int(in_c.data_ptr())
            )
            io_c.bind_output(
                self._ort_camp_out, "cuda", 0, np.float32, list(y_c.shape), int(y_c.data_ptr())
            )

            y_w = None
            io_w = None
            if need_wesp and in_w is not None:
                y_w = torch.empty((run_n, self._wesp_dim), device="cuda", dtype=torch.float32)
                io_w = self._ort_wesp.io_binding()
                io_w.bind_input(
                    self._ort_wesp_in, "cuda", 0, np.float32, list(in_w.shape), int(in_w.data_ptr())
                )
                io_w.bind_output(
                    self._ort_wesp_out, "cuda", 0, np.float32, list(y_w.shape), int(y_w.data_ptr())
                )

            # 同步 PyTorch 默认流，保证 GPU Fbank 写入完成后再交由 ORT CUDA 流读取
            torch.cuda.current_stream().synchronize()
            self._ort_camp.run_with_iobinding(io_c)
            io_c.synchronize_outputs()
            if need_wesp and io_w is not None:
                self._ort_wesp.run_with_iobinding(io_w)
                io_w.synchronize_outputs()

            raw_c = y_c[:real_n].cpu().numpy()
            raw_w = y_w[:real_n].cpu().numpy() if (need_wesp and y_w is not None) else None
        except Exception as exc:
            msg = str(exc)
            if real_n > 1 and (
                "BFCArena" in msg or "AllocateRaw" in msg or "out of memory" in msg.lower()
            ):
                mid = real_n // 2
                self._run_gpu_tensors_iobinding(
                    fc_batch[:mid],
                    fw_batch[:mid] if fw_batch is not None else None,
                    orig_indices[:mid],
                    out,
                    need_wesp=need_wesp,
                )
                self._run_gpu_tensors_iobinding(
                    fc_batch[mid:],
                    fw_batch[mid:] if fw_batch is not None else None,
                    orig_indices[mid:],
                    out,
                    need_wesp=need_wesp,
                )
                return
            raise

        self._store_embedding_outputs(orig_indices, raw_c, raw_w, out, need_wesp=need_wesp)

    def _flush_gpu_buckets(
        self,
        buckets: Dict[int, List[Tuple[int, np.ndarray, Optional[np.ndarray]]]],
        out: List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]],
        *,
        need_wesp: bool = True,
    ) -> None:
        """按固定总帧预算与档位化尾批执行前向，避免碎 Batch 与 cuDNN 反复搜参."""
        frame_budget = self._frame_budget(need_wesp=need_wesp)
        for t_frames, items in buckets.items():
            eff_bs = max(1, min(self.batch_size, frame_budget // max(1, int(t_frames))))
            for off in range(0, len(items), eff_bs):
                sub = items[off : off + eff_bs]
                pad_to = self._pick_tail_pad(len(sub), eff_bs)
                self._run_gpu_chunk(sub, out, need_wesp=need_wesp, pad_to=pad_to)
        buckets.clear()

    def _run_bucket_wavs_gpu(
        self,
        sample_len: int,
        items: Sequence[Any],
        load_macro_gpu: Callable[[Sequence[Any], int], Any],
        get_orig_idx: Callable[[Any], int],
        out: List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]],
        *,
        need_wesp: bool,
    ) -> None:
        """对同长度音频桶执行流式 GPU Fbank + 跨块无碎片 Batch 拼接 + IOBinding 零拷贝推理."""
        assert self._gpu_fbank is not None and self._torch is not None
        torch = self._torch
        t_frames = (sample_len + 80) // 160
        if t_frames < 10:
            return
        frame_budget = self._frame_budget(need_wesp=need_wesp)
        eff_bs = max(1, min(self.batch_size, frame_budget // max(1, int(t_frames))))
        # 按采样点预算（~6M samples）限制单波 GPU Fbank 规模，防止长句桶（T=260/360）因 macro_n=512
        # 导致 PyTorch CUDA 显存池暴涨至 4GB+，进而与双 ONNX 会话叠加挤爆 12GB 显存触发 WDDM 共享内存换页
        max_fbank_n = max(eff_bs, 6_000_000 // max(1, int(sample_len)))
        macro_n = min(max(eff_bs * 2, 128), max_fbank_n)

        rem_fc: Any = None
        rem_fw: Any = None
        rem_idx: List[int] = []

        for m_off in range(0, len(items), macro_n):
            macro = items[m_off : m_off + macro_n]
            wavs_gpu = load_macro_gpu(macro, sample_len)
            if wavs_gpu is None or int(wavs_gpu.shape[0]) == 0:
                continue

            with torch.no_grad():
                valid_mask = wavs_gpu.square().mean(dim=1) >= _SILENCE_RMS_SQ_INT16
                valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                if int(valid_pos.numel()) == 0:
                    continue
                if int(valid_pos.numel()) < int(wavs_gpu.shape[0]):
                    wavs_valid = wavs_gpu.index_select(0, valid_pos)
                    valid_idx = [get_orig_idx(macro[int(k)]) for k in valid_pos.cpu().tolist()]
                else:
                    wavs_valid = wavs_gpu
                    valid_idx = [get_orig_idx(it) for it in macro]

            pair_fb = self._gpu_fbank.compute_batch(wavs_valid, need_wesp=need_wesp)
            if pair_fb is None:
                continue
            cur_fc, cur_fw = pair_fb

            if rem_idx:
                cur_fc = torch.cat([rem_fc, cur_fc], dim=0)
                if need_wesp and rem_fw is not None and cur_fw is not None:
                    cur_fw = torch.cat([rem_fw, cur_fw], dim=0)
                cur_idx = rem_idx + valid_idx
                rem_fc = None
                rem_fw = None
                rem_idx = []
            else:
                cur_idx = valid_idx

            total_cur = len(cur_idx)
            full_end = (total_cur // eff_bs) * eff_bs
            for b_off in range(0, full_end, eff_bs):
                self._run_gpu_tensors_iobinding(
                    cur_fc[b_off : b_off + eff_bs],
                    cur_fw[b_off : b_off + eff_bs] if (need_wesp and cur_fw is not None) else None,
                    cur_idx[b_off : b_off + eff_bs],
                    out,
                    need_wesp=need_wesp,
                    pad_to=None,
                )

            if full_end < total_cur:
                rem_fc = cur_fc[full_end:].clone()
                rem_fw = cur_fw[full_end:].clone() if (need_wesp and cur_fw is not None) else None
                rem_idx = cur_idx[full_end:]

        if rem_idx:
            pad_to = self._pick_tail_pad(len(rem_idx), eff_bs)
            self._run_gpu_tensors_iobinding(
                rem_fc,
                rem_fw,
                rem_idx,
                out,
                need_wesp=need_wesp,
                pad_to=pad_to,
            )

    def extract_pairs_batch(
        self,
        segments: Sequence[np.ndarray],
        sr: int,
        *,
        need_wesp: bool = True,
    ) -> List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]]:
        """按帧长全局分桶执行无填充 GPU 批量声纹提取（优先 GPU Fbank + IOBinding 零拷贝）."""
        out: List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]] = [None] * len(segments)
        if not segments:
            return out

        if self.device != "cuda":
            for idx, seg in enumerate(segments):
                out[idx] = self._extract_pair_cpu(seg, sr, need_wesp=need_wesp)
            return out

        min_len = int(0.45 * sr)
        if getattr(self, "_gpu_fbank", None) is not None and self._torch is not None and sr == 16000:
            torch = self._torch
            len_buckets: Dict[int, List[Tuple[int, np.ndarray]]] = {}
            for idx, seg in enumerate(segments):
                if len(seg) < min_len:
                    continue
                len_buckets.setdefault(len(seg), []).append((idx, seg))

            def _load_seg_macro(macro: Sequence[Tuple[int, np.ndarray]], _slen: int) -> Any:
                arr = np.stack([np.asarray(it[1], dtype=np.float32) for it in macro], axis=0)
                return torch.from_numpy(arr).to(device="cuda", dtype=torch.float32).mul_(32768.0)

            for sample_len, bucket_items in len_buckets.items():
                self._run_bucket_wavs_gpu(
                    sample_len,
                    bucket_items,
                    _load_seg_macro,
                    lambda it: int(it[0]),
                    out,
                    need_wesp=need_wesp,
                )
            return out

        flush_limit = 1536 if need_wesp else 3072
        buckets: Dict[int, List[Tuple[int, np.ndarray, Optional[np.ndarray]]]] = {}
        buffered = 0
        for idx, seg in enumerate(segments):
            if len(seg) < min_len:
                continue
            if float(np.sqrt(np.mean(seg * seg) + 1e-12)) < 0.004:
                continue
            pair_fb = self._compute_fbank_pair(seg, sr, need_wesp=need_wesp)
            if pair_fb is None:
                continue
            fc, fw = pair_fb
            t_frames = int(fc.shape[0])
            buckets.setdefault(t_frames, []).append((idx, fc, fw))
            buffered += 1
            if buffered >= flush_limit:
                self._flush_gpu_buckets(buckets, out, need_wesp=need_wesp)
                buffered = 0

        if buffered > 0:
            self._flush_gpu_buckets(buckets, out, need_wesp=need_wesp)
        return out

    def extract_spans_batch(
        self,
        fetch_seg: Callable[[int, int], np.ndarray],
        spans: Sequence[Tuple[int, int]],
        sr: int,
        *,
        need_wesp: bool = True,
        batch_int16_fetcher: Optional[Callable[[Sequence[Tuple[int, int]], int], np.ndarray]] = None,
    ) -> List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]]:
        """全局按桶流式读取切片并送入 GPU（优先 memmap int16 + GPU Fbank + IOBinding 零拷贝）."""
        out: List[Optional[Tuple[np.ndarray, Optional[np.ndarray]]]] = [None] * len(spans)
        if not spans:
            return out

        min_len = int(0.45 * sr)
        if self.device != "cuda":
            for idx, (i0, i1) in enumerate(spans):
                if i1 - i0 < min_len:
                    continue
                out[idx] = self._extract_pair_cpu(fetch_seg(i0, i1), sr, need_wesp=need_wesp)
            return out

        if getattr(self, "_gpu_fbank", None) is not None and self._torch is not None and sr == 16000:
            torch = self._torch
            len_buckets: Dict[int, List[Tuple[int, int, int]]] = {}
            for idx, (i0, i1) in enumerate(spans):
                slen = i1 - i0
                if slen < min_len:
                    continue
                len_buckets.setdefault(slen, []).append((idx, i0, i1))

            if batch_int16_fetcher is not None:
                def _load_macro_i16(macro: Sequence[Tuple[int, int, int]], slen: int) -> Any:
                    arr_i16 = batch_int16_fetcher([(it[1], it[2]) for it in macro], slen)
                    return torch.from_numpy(arr_i16).to(device="cuda", dtype=torch.float32)

                loader = _load_macro_i16
            else:
                def _load_macro_f32(macro: Sequence[Tuple[int, int, int]], slen: int) -> Any:
                    buf = np.zeros((len(macro), slen), dtype=np.float32)
                    for r_i, (_, s0, s1) in enumerate(macro):
                        seg = fetch_seg(s0, s1)
                        n = min(len(seg), slen)
                        if n > 0:
                            buf[r_i, :n] = seg[:n]
                    return torch.from_numpy(buf).to(device="cuda", dtype=torch.float32).mul_(32768.0)

                loader = _load_macro_f32

            for sample_len, bucket_items in len_buckets.items():
                self._run_bucket_wavs_gpu(
                    sample_len,
                    bucket_items,
                    loader,
                    lambda it: int(it[0]),
                    out,
                    need_wesp=need_wesp,
                )
            return out

        flush_limit = 1536 if need_wesp else 3072
        buckets: Dict[int, List[Tuple[int, np.ndarray, Optional[np.ndarray]]]] = {}
        buffered = 0
        for idx, (i0, i1) in enumerate(spans):
            if i1 - i0 < min_len:
                continue
            seg = fetch_seg(i0, i1)
            if len(seg) < min_len:
                continue
            if float(np.sqrt(np.mean(seg * seg) + 1e-12)) < 0.004:
                continue
            pair_fb = self._compute_fbank_pair(seg, sr, need_wesp=need_wesp)
            if pair_fb is None:
                continue
            fc, fw = pair_fb
            t_frames = int(fc.shape[0])
            buckets.setdefault(t_frames, []).append((idx, fc, fw))
            buffered += 1
            if buffered >= flush_limit:
                self._flush_gpu_buckets(buckets, out, need_wesp=need_wesp)
                buffered = 0

        if buffered > 0:
            self._flush_gpu_buckets(buckets, out, need_wesp=need_wesp)
        return out

    def score_window(
        self,
        vc: np.ndarray,
        vj: Optional[np.ndarray],
        candidates: Sequence[str],
    ) -> Tuple[str, List[str], bool, float, float]:
        """返回 (label, speakers, is_overlap, top1_cos, top1_prob)."""
        cidx = [self.idx_map[c] for c in candidates if c in self.idx_map]
        cands = [self.members[i] for i in cidx]
        if not cands:
            return NON_MEMBER_LABEL, [], False, 0.0, 0.0

        cos_map: Dict[str, float] = {}
        for c, ci in zip(cands, cidx):
            sims = self._camp_by_cls[ci] @ vc
            k = min(5, len(sims))
            cos_map[c] = float(np.partition(sims, -k)[-k:].mean())

        if len(cands) == 1:
            only = cands[0]
            c_sc = cos_map[only]
            if c_sc < self.reject_cos_th:
                return NON_MEMBER_LABEL, [], False, c_sc, min(0.99, max(0.0, 1.0 - c_sc))
            return only, [only], False, c_sc, min(0.99, max(0.5, c_sc + 0.25))

        assert vj is not None
        lg = (vj @ self.W + self.b)[cidx].astype(np.float64)
        lg -= lg.max()
        p = np.exp(lg)
        p /= p.sum()
        pmap = {c: float(p[i]) for i, c in enumerate(cands)}
        ranked = sorted(cands, key=lambda c: pmap[c], reverse=True)
        t1 = ranked[0]
        t2 = ranked[1]
        max_cos = max(cos_map.values())

        if max_cos < self.reject_cos_th:
            return NON_MEMBER_LABEL, [], False, max_cos, pmap[t1]

        # 校准后的精准重叠/合唱条件：双人余弦均 >=0.40 且 Softmax 概率胶着 (gap<=0.25)
        is_ov = bool(
            cos_map[t1] >= 0.40
            and cos_map[t2] >= 0.40
            and (pmap[t1] - pmap[t2]) <= 0.25
            and pmap[t2] >= 0.30
        )
        if is_ov:
            return f"{t1}+{t2}", [t1, t2], True, cos_map[t1], pmap[t1]

        return t1, [t1], False, cos_map[t1], pmap[t1]

    def _identify_part_core(
        self,
        fetch_seg: Callable[[int, int], np.ndarray],
        total_samples: int,
        sr: int,
        subtitles: Sequence[Tuple[int, float, float, str]],
        *,
        up_name: str,
        pub_date: str,
        scene_type: str,
        title: str = "",
        candidates: Optional[Sequence[str]] = None,
        extra_meta: Any = None,
        batch_int16_fetcher: Optional[Callable[[Sequence[Tuple[int, int]], int], np.ndarray]] = None,
    ) -> List[Tuple[int, str, float]]:
        """流式按区间执行全片分桶批量声纹标注与局部上下文平滑（零整片音频常驻内存）."""
        cands = active_candidates_for_video(
            up_name=up_name,
            pub_date=pub_date,
            scene_type=scene_type,
            title=title,
            candidates=candidates,
            extra_meta=extra_meta,
        )
        total_audio_sec = total_samples / float(sr) if sr > 0 else 0.0
        use_snap = self.device == "cuda"
        solo_only = len(cands) <= 1
        need_wesp = not solo_only
        solo_buckets = _SOLO_BUCKET_SAMPLES if solo_only else None

        def _bounds(
            ws: float,
            we: float,
            *,
            bucket_override: Optional[Sequence[int]] = None,
        ) -> Tuple[int, int]:
            we_c = min(we, total_audio_sec)
            if use_snap:
                return _snap_audio_bounds(
                    ws,
                    we_c,
                    total_samples,
                    sr,
                    bucket_samples=bucket_override if bucket_override is not None else solo_buckets,
                )
            return max(0, int(ws * sr)), min(total_samples, int(we_c * sr))

        # Phase 1: 仅收集 (i0, i1) 整数区间，流式读片分波送 GPU，不占用整片内存
        phase1_spans: List[Tuple[int, int]] = []
        line_plans: List[Tuple[str, Any]] = []

        for sid, s0, e0, _ in subtitles:
            dur = max(0.0, e0 - s0)
            if dur < 1.35 or len(cands) <= 1:
                pad = max(0.08, (0.85 - dur) * 0.5) if dur < 0.85 else 0.08
                seg_idx = len(phase1_spans)
                phase1_spans.append(_bounds(max(0.0, s0 - pad), e0 + pad))
                line_plans.append(("single", seg_idx))
                continue

            if dur <= 2.3:
                mid = (s0 + e0) * 0.5
                wins = [(s0, min(e0, mid + 0.15)), (max(s0, mid - 0.15), e0)]
            else:
                wins = []
                t = s0
                while t + 0.70 <= e0 + 0.05:
                    we = min(e0, t + 0.95)
                    if we - t >= 0.60:
                        wins.append((t, we))
                    if we >= e0:
                        break
                    t += 0.50

            w_indices: List[int] = []
            for ws, we in wins:
                w_indices.append(len(phase1_spans))
                phase1_spans.append(_bounds(ws, we))
            line_plans.append(("multi", w_indices))

        phase1_pairs = self.extract_spans_batch(
            fetch_seg,
            phase1_spans,
            sr,
            need_wesp=need_wesp,
            batch_int16_fetcher=batch_int16_fetcher,
        )

        def _score_phase1(
            use_cands: Sequence[str],
        ) -> Tuple[List[Tuple[int, float, float, str, float]], List[int], List[Tuple[int, int]]]:
            res_list: List[Tuple[int, float, float, str, float]] = [
                (sid, s0, e0, "", 0.0) for sid, s0, e0, _ in subtitles
            ]
            fb_indices: List[int] = []
            fb_spans: List[Tuple[int, int]] = []

            for line_idx, ((sid, s0, e0, _), (mode, ref)) in enumerate(zip(subtitles, line_plans)):
                if mode == "single":
                    pair = phase1_pairs[ref]
                    if pair is None:
                        continue
                    lbl, _, _, cs, pr = self.score_window(pair[0], pair[1], use_cands)
                    conf = round(
                        min(0.99, max(0.0, 0.5 * cs + 0.5 * pr))
                        if lbl != NON_MEMBER_LABEL
                        else min(0.99, max(0.0, 1.0 - cs)),
                        3,
                    )
                    res_list[line_idx] = (sid, s0, e0, lbl, conf)
                    continue

                ord_sp: List[str] = []
                votes: Counter[str] = Counter()
                best_conf: Dict[str, float] = {}
                for seg_idx in ref:
                    pair = phase1_pairs[seg_idx]
                    if pair is None:
                        continue
                    lbl, sps, is_ov, cs, pr = self.score_window(pair[0], pair[1], use_cands)
                    if lbl == NON_MEMBER_LABEL or not sps:
                        continue
                    if is_ov:
                        for sp in sps:
                            votes[sp] += 1
                            best_conf[sp] = max(best_conf.get(sp, 0.0), 0.5 * cs + 0.5 * pr)
                            if sp not in ord_sp:
                                ord_sp.append(sp)
                    elif pr >= 0.72 and cs >= 0.42:
                        sp = sps[0]
                        votes[sp] += 1
                        best_conf[sp] = max(best_conf.get(sp, 0.0), 0.5 * cs + 0.5 * pr)
                        if sp not in ord_sp:
                            ord_sp.append(sp)

                uniq = [s for s in ord_sp if votes[s] >= 1]
                if not uniq:
                    fb_indices.append(line_idx)
                    # 回退整句统一对齐到 5 档粗桶（80/120/180/260/360 帧），避免 EXHAUSTIVE cuDNN 为偶发长句反复搜参
                    fb_spans.append(_bounds(s0, e0, bucket_override=_SOLO_BUCKET_SAMPLES))
                elif len(uniq) == 1:
                    sp = uniq[0]
                    res_list[line_idx] = (sid, s0, e0, sp, round(min(0.99, best_conf[sp]), 3))
                else:
                    top2 = sorted(uniq, key=lambda s: votes[s], reverse=True)[:2]
                    top2_ord = [s for s in ord_sp if s in top2]
                    conf = round(min(0.99, max(best_conf[s] for s in top2_ord)), 3)
                    res_list[line_idx] = (sid, s0, e0, "+".join(top2_ord), conf)
            return res_list, fb_indices, fb_spans

        raw_results, fallback_line_indices, fallback_spans = _score_phase1(cands)

        # 双播自动裁剪未出场成员：若 scene_type=='duo' 且未手工锁定候选，
        # 复用已提取的 Phase 1 声纹向量（零额外 GPU 开销）：
        #   a) 若仅主播一人占 >= 92%（其余候选合计 < 8%），说明实际为误标单播，自动缩窄为 [up_name]；
        #   b) 若初筛含 >=3 人且主播+第一搭档占 >= 80% 且第一搭档 >= 2.5 倍第 3 人，裁掉未到场第 3 人。
        if (
            scene_type == "duo"
            and len(cands) >= 2
            and up_name in cands
            and not candidates
            and not extract_extra_meta_candidates(extra_meta)
        ):
            solo_counts: Counter[str] = Counter()
            for _, _, _, lbl, _ in raw_results:
                if lbl in cands:
                    solo_counts[lbl] += 1
            total_member_lines = sum(solo_counts.values())
            others_ranked = sorted(
                [(m, solo_counts[m]) for m in cands if m != up_name],
                key=lambda kv: kv[1],
                reverse=True,
            )
            if total_member_lines >= 100 and others_ranked:
                top_partner, top_cnt = others_ranked[0]
                second_cnt = others_ranked[1][1] if len(others_ranked) > 1 else 0
                others_sum = sum(cnt for _, cnt in others_ranked)
                if solo_counts[up_name] >= 250 and (others_sum / float(total_member_lines)) < 0.08:
                    cands = [up_name]
                    raw_results, fallback_line_indices, fallback_spans = _score_phase1(cands)
                elif (
                    len(cands) > 2
                    and solo_counts[up_name] >= 40
                    and top_cnt >= 60
                    and (solo_counts[up_name] + top_cnt) / float(total_member_lines) >= 0.80
                    and (second_cnt == 0 or top_cnt >= 2.5 * second_cnt)
                ):
                    cands = [up_name, top_partner]
                    raw_results, fallback_line_indices, fallback_spans = _score_phase1(cands)

        # Phase 2: 仅对滑窗未达成高置信投票的少量长句，整句流式批量回退识别一次
        if fallback_spans:
            fb_pairs = self.extract_spans_batch(
                fetch_seg,
                fallback_spans,
                sr,
                need_wesp=need_wesp,
                batch_int16_fetcher=batch_int16_fetcher,
            )
            for line_idx, pair in zip(fallback_line_indices, fb_pairs):
                if pair is None:
                    continue
                sid, s0, e0, _ = subtitles[line_idx]
                lbl, _, _, cs, pr = self.score_window(pair[0], pair[1], cands)
                conf = round(
                    min(0.99, max(0.0, 0.5 * cs + 0.5 * pr))
                    if lbl != NON_MEMBER_LABEL
                    else min(0.99, max(0.0, 1.0 - cs)),
                    3,
                )
                raw_results[line_idx] = (sid, s0, e0, lbl, conf)

        # Phase 3: 局部上下文平滑：被同一位高置信发言人紧贴包夹的超短句（<0.9s，置信度<0.65）顺滑归入
        smoothed: List[Tuple[int, str, float]] = []
        n = len(raw_results)
        for i, (sid, s0, e0, lbl, conf) in enumerate(raw_results):
            if (e0 - s0) < 0.90 and conf < 0.65 and 0 < i < n - 1:
                _, _, prev_e, prev_l, prev_c = raw_results[i - 1]
                _, next_s, _, next_l, next_c = raw_results[i + 1]
                if (
                    prev_l
                    and prev_l == next_l
                    and prev_l != NON_MEMBER_LABEL
                    and "+" not in prev_l
                    and prev_c >= 0.68
                    and next_c >= 0.68
                    and (s0 - prev_e) <= 2.0
                    and (next_s - e0) <= 2.0
                ):
                    lbl = prev_l
                    conf = round(min(prev_c, next_c) * 0.9, 3)
            smoothed.append((sid, lbl, conf))
        return smoothed

    def identify_part(
        self,
        audio: np.ndarray,
        sr: int,
        subtitles: Sequence[Tuple[int, float, float, str]],
        *,
        up_name: str,
        pub_date: str,
        scene_type: str,
        title: str = "",
        candidates: Optional[Sequence[str]] = None,
        extra_meta: Any = None,
    ) -> List[Tuple[int, str, float]]:
        """对内存中已加载的音频数组执行声纹标注（兼容直接传数组调用）."""
        return self._identify_part_core(
            lambda i0, i1: audio[i0:i1],
            len(audio),
            sr,
            subtitles,
            up_name=up_name,
            pub_date=pub_date,
            scene_type=scene_type,
            title=title,
            candidates=candidates,
            extra_meta=extra_meta,
        )

    def identify_part_from_wav(
        self,
        wav_path: Path,
        subtitles: Sequence[Tuple[int, float, float, str]],
        *,
        up_name: str,
        pub_date: str,
        scene_type: str,
        title: str = "",
        candidates: Optional[Sequence[str]] = None,
        extra_meta: Any = None,
    ) -> List[Tuple[int, str, float]]:
        """零常驻内存流式读取 WAV 并执行全片分桶批量声纹标注（彻底杜绝 2~4 小时录播 RAM OOM）."""
        with WavSliceReader(wav_path) as reader:
            try:
                return self._identify_part_core(
                    reader.read_float32,
                    reader.total_samples,
                    reader.sr,
                    subtitles,
                    up_name=up_name,
                    pub_date=pub_date,
                    scene_type=scene_type,
                    title=title,
                    candidates=candidates,
                    extra_meta=extra_meta,
                    batch_int16_fetcher=reader.read_int16_batch if reader.supports_int16_batch else None,
                )
            finally:
                if self.device == "cuda" and self._torch is not None:
                    try:
                        if self._torch.cuda.memory_reserved() > 1_200_000_000:
                            self._torch.cuda.empty_cache()
                    except Exception:
                        pass


def _watch_along_sql_clause() -> str:
    parts = [f"title LIKE '%{kw}%'" for kw in WATCH_ALONG_KEYWORDS]
    return f"({' OR '.join(parts)})"


def list_voiceprint_targets(
    db: CorpusDB,
    *,
    scope: str = "multi_and_watch",
    limit: int = 0,
    shard_index: int = 0,
    shard_total: int = 1,
    force: bool = False,
    bvids: Optional[Sequence[str]] = None,
    page: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """列出待执行声纹发言人标注的分 P 列表（支持断点续跑、指定 BV/分P 与多进程分片）."""
    db.init_db()
    # 珈乐不在 6 人声纹库内，其个人单播直接归属「珈乐」而不送入 6 人声纹模型误判
    clauses = ["subtitle_status = 'ok'", "line_count > 0", "duration_sec >= 15", "up_name != '珈乐'"]
    params: List[Any] = []
    bvid_list = [str(b).strip() for b in (bvids or []) if str(b).strip()]
    if bvid_list:
        placeholders = ",".join("?" for _ in bvid_list)
        clauses.append(f"bvid IN ({placeholders})")
        params.extend(bvid_list)
    if page is not None and int(page) > 0:
        clauses.append("page = ?")
        params.append(int(page))
    if not force:
        clauses.append("voiceprint_status != 'ok'")
    # 显式指定 BV 号时跳过范围过滤，允许对任意指定场次/单播重跑声纹
    if not bvid_list:
        if scope == "multi_only":
            clauses.append("scene_type IN ('duo', 'group', 'special')")
        elif scope == "multi_and_watch":
            clauses.append(
                f"(scene_type IN ('duo', 'group', 'special') OR (scene_type = 'solo' AND {_watch_along_sql_clause()}))"
            )
    where_sql = " AND ".join(clauses)
    with db.session() as conn:
        rows = conn.execute(
            f"""
            SELECT bvid, page, cid, up_name, title, pub_date, duration_sec, scene_type, line_count, extra_meta
              FROM videos
             WHERE {where_sql}
             ORDER BY pub_date DESC, bvid ASC, page ASC
            """,
            params,
        ).fetchall()
    items = [dict(r) for r in rows]
    if shard_total > 1:
        items = [it for idx, it in enumerate(items) if idx % shard_total == shard_index]
    if limit > 0:
        items = items[:limit]
    return items


def get_voiceprint_progress(db: CorpusDB) -> Dict[str, Any]:
    """统计声纹标注实时进度（供 /debug 控制台进度条展示）."""
    db.init_db()
    watch_sql = _watch_along_sql_clause()
    with db.session() as conn:
        target_row = conn.execute(
            f"""
            SELECT COUNT(*) AS total_parts,
                   COALESCE(SUM(CASE WHEN voiceprint_status = 'ok' THEN 1 ELSE 0 END), 0) AS done_parts,
                   COALESCE(SUM(CASE WHEN voiceprint_status != 'ok' THEN duration_sec ELSE 0 END), 0) AS rem_dur,
                   COALESCE(SUM(duration_sec), 0) AS total_dur
              FROM videos
             WHERE subtitle_status = 'ok'
               AND line_count > 0
               AND duration_sec >= 15
               AND up_name != '珈乐'
               AND (scene_type IN ('duo', 'group', 'special') OR (scene_type = 'solo' AND {watch_sql}))
            """
        ).fetchone()
        any_done = conn.execute(
            "SELECT COUNT(*) AS c, COALESCE(SUM(line_count), 0) AS lines FROM videos WHERE voiceprint_status = 'ok'"
        ).fetchone()
        all_row = conn.execute(
            """
            SELECT COUNT(*) AS total_parts,
                   COALESCE(SUM(CASE WHEN voiceprint_status = 'ok' THEN 1 ELSE 0 END), 0) AS done_parts,
                   COALESCE(SUM(CASE WHEN voiceprint_status != 'ok' THEN duration_sec ELSE 0 END), 0) AS rem_dur,
                   COALESCE(SUM(duration_sec), 0) AS total_dur
              FROM videos
             WHERE subtitle_status = 'ok'
               AND line_count > 0
               AND duration_sec >= 15
            """
        ).fetchone()
    total_p = int(target_row["total_parts"] or 0)
    done_p = int(target_row["done_parts"] or 0)
    rem_p = max(0, total_p - done_p)
    total_dur = int(target_row["total_dur"] or 0)
    rem_dur = int(target_row["rem_dur"] or 0)
    pct = round((done_p / total_p) * 100.0, 1) if total_p > 0 else 100.0
    all_total_p = int(all_row["total_parts"] or 0)
    all_done_p = int(all_row["done_parts"] or 0)
    all_rem_p = max(0, all_total_p - all_done_p)
    all_rem_dur = int(all_row["rem_dur"] or 0)
    all_total_dur = int(all_row["total_dur"] or 0)
    all_pct = round((all_done_p / all_total_p) * 100.0, 1) if all_total_p > 0 else 100.0
    bank_ready = (
        (VOICEPRINT_CACHE_DIR / CAMP_MODEL_NAME).exists()
        and (VOICEPRINT_CACHE_DIR / WESP_MODEL_NAME).exists()
        and (
            (VOICEPRINT_CACHE_DIR / BANK_FILE_NAME).exists()
            or all((VOICEPRINT_CACHE_DIR / f"v3_feats_{m}.npz").exists() for m in VOICEPRINT_MEMBERS)
        )
    )
    cuda_ok = is_voiceprint_cuda_available()
    return {
        "targets_total": total_p,
        "done_parts": done_p,
        "remaining_parts": rem_p,
        "remaining_hours": round(rem_dur / 3600.0, 1),
        "total_hours": round(total_dur / 3600.0, 1),
        "pct_parts": pct,
        "all_total_parts": all_total_p,
        "all_done_parts": int(any_done["c"] or 0),
        "all_remaining_parts": all_rem_p,
        "all_remaining_hours": round(all_rem_dur / 3600.0, 1),
        "all_total_hours": round(all_total_dur / 3600.0, 1),
        "all_pct_parts": all_pct,
        "all_done_lines": int(any_done["lines"] or 0),
        "model_ready": bank_ready,
        "cuda_available": cuda_ok,
        "compute_backend": "CUDA GPU (onnxruntime-gpu)" if cuda_ok else "CPU (sherpa-onnx)",
    }


def auto_tag_unknown_before_voiceprint(
    db: CorpusDB,
    cfg: AppConfig,
    *,
    bvids: Optional[Sequence[str]] = None,
    page: Optional[int] = None,
    emit: Optional[ProgressCallback] = None,
) -> int:
    """声纹标注前防呆：自动对已有字幕但仍为 unknown 且未锁定的分 P 执行场景初筛，避免单播误走多人候选集."""
    db.init_db()
    clauses = [
        "subtitle_status = 'ok'",
        "line_count > 0",
        "scene_type = 'unknown'",
        "scene_locked = 0",
    ]
    params: List[Any] = []
    bvid_list = [str(b).strip() for b in (bvids or []) if str(b).strip()]
    if bvid_list:
        placeholders = ",".join("?" for _ in bvid_list)
        clauses.append(f"bvid IN ({placeholders})")
        params.extend(bvid_list)
    if page is not None and int(page) > 0:
        clauses.append("page = ?")
        params.append(int(page))

    with db.session() as conn:
        videos = [
            dict(r)
            for r in conn.execute(
                f"SELECT * FROM videos WHERE {' AND '.join(clauses)} ORDER BY pub_date DESC, bvid ASC, page ASC",
                params,
            ).fetchall()
        ]
    if not videos:
        return 0

    tagged = 0
    summaries: List[str] = []
    for vid in videos:
        with db.session() as conn:
            sub_rows = conn.execute(
                "SELECT start_sec, content FROM subtitles WHERE bvid = ? AND page = ? ORDER BY start_sec ASC",
                (vid["bvid"], vid["page"]),
            ).fetchall()
        subs = [(float(r["start_sec"]), str(r["content"])) for r in sub_rows]
        if not subs:
            continue
        res = classify_video_scene(vid, subs, cfg.members, fallback_solo=True)
        if res.new_scene_type == "unknown":
            continue
        reason_json = json.dumps(
            {
                "reasons": res.reasons,
                "detected_other_members": res.detected_members,
            },
            ensure_ascii=False,
        )
        db.update_scene_type(
            res.bvid,
            res.page,
            res.new_scene_type,
            confidence=res.confidence,
            reason=reason_json,
            lock=False,
        )
        tagged += 1
        if len(summaries) < 5:
            summaries.append(f"{res.bvid} P{res.page}->{res.new_scene_type}")

    if tagged > 0 and emit:
        preview = ", ".join(summaries) + ("..." if tagged > len(summaries) else "")
        emit(f"[场景预判] 声纹前已自动初筛 {tagged} 个 unknown 分 P（{preview}）。")
    return tagged


def run_voiceprint_batch(
    db: CorpusDB,
    cfg: AppConfig,
    *,
    scope: str = "multi_and_watch",
    limit: int = 0,
    shard_index: int = 0,
    shard_total: int = 1,
    device: str = "auto",
    batch_size: int = 128,
    num_threads: int = 4,
    prefetch: int = 6,
    force: bool = False,
    bvids: Optional[Sequence[str]] = None,
    page: Optional[int] = None,
    candidates: Optional[Sequence[str]] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """后台流水线批量声纹标注（多线程并发预取音频 + GPU 批量推理 + WAL 事务写库 + 立即删临时音频）."""
    raw_emit = progress_cb or (lambda msg: print(msg, flush=True))
    emit_broken = False

    def emit(msg: str) -> None:
        nonlocal emit_broken
        if emit_broken:
            return
        try:
            raw_emit(msg)
        except (BrokenPipeError, OSError):
            emit_broken = True
    explicit_cands = parse_voiceprint_candidates(candidates, strict=True) if candidates else []
    if explicit_cands and not [str(b).strip() for b in (bvids or []) if str(b).strip()]:
        raise ValueError("手动指定声纹候选成员 (candidates) 时必须同时指定 --bvid，防止误缩窄全库候选集。")
    # 珈乐单播不进入 6 人声纹模型：自动将所有已有字幕且未标注的珈乐个人场次直接归属「珈乐」
    if shard_index == 0:
        with db.session() as conn:
            pending_carol = conn.execute(
                """
                SELECT COUNT(*) FROM videos
                 WHERE up_name = '珈乐' AND subtitle_status = 'ok' AND line_count > 0
                   AND voiceprint_status != 'ok'
                """
            ).fetchone()[0]
            if pending_carol:
                conn.execute(
                    """
                    UPDATE subtitles
                       SET speaker_name = '珈乐', speaker_conf = 1.0
                     WHERE up_name = '珈乐'
                       AND bvid IN (
                           SELECT bvid FROM videos
                            WHERE up_name = '珈乐' AND subtitle_status = 'ok' AND line_count > 0
                       )
                    """
                )
                conn.execute(
                    """
                    UPDATE videos
                       SET voiceprint_status = 'ok',
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE up_name = '珈乐' AND subtitle_status = 'ok' AND line_count > 0
                    """
                )
                emit(f"[自动归属] 已将 {pending_carol} 个珈乐单播分 P 发言人直接标为「珈乐」。")
        auto_tag_unknown_before_voiceprint(db, cfg, bvids=bvids, page=page, emit=emit)
    targets = list_voiceprint_targets(
        db,
        scope=scope,
        limit=limit,
        shard_index=shard_index,
        shard_total=shard_total,
        force=force,
        bvids=bvids,
        page=page,
    )
    shard_tag = f"[分片 {shard_index + 1}/{shard_total}] " if shard_total > 1 else ""
    if not targets:
        emit(f"{shard_tag}没有待声纹标注的分 P（全部已完成）。")
        return {"targets": 0, "done": 0, "failed": 0, "lines_labeled": 0}

    emit(
        f"{shard_tag}选中 {len(targets)} 个分 P (scope={scope})，正在加载 CAM++ & WeSpeaker 双模型 (device={device})..."
    )
    engine = VoiceprintEngine(device=device, batch_size=batch_size, num_threads=num_threads)
    n_prefetch = max(1, min(8, int(prefetch)))
    emit(f"{shard_tag}声纹引擎就绪：{engine.backend}，并发下载/转码线程={n_prefetch}")
    tmp_root = Path(tempfile.gettempdir()) / "zhijiang_vp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    # 启动前自动清理历史残留的孤儿临时音频（单分片清理 5 秒前旧文件；多分片清理 30 分钟前旧文件避免误伤同批兄弟进程）
    stale_age = 5.0 if shard_total <= 1 else 1800.0
    now_ts = time.time()
    cleaned_old = 0
    for old_f in list(tmp_root.glob("*")):
        if not old_f.is_file() or old_f.suffix.lower() not in (".wav", ".m4a", ".tmp"):
            continue
        try:
            if (now_ts - old_f.stat().st_mtime) >= stale_age:
                old_f.unlink(missing_ok=True)
                cleaned_old += 1
        except OSError:
            pass
    if cleaned_old > 0:
        emit(f"{shard_tag}已自动清理历史残留临时音频 {cleaned_old} 个。")

    # 共享任务索引队列 + 多线程并发预取（限制缓冲上限 <=6，喂饱 FP16 高速推理同时控制临时 WAV 占用）
    src_q: "queue.Queue[Optional[Tuple[int, Dict[str, Any]]]]" = queue.Queue()
    for idx, item in enumerate(targets, 1):
        src_q.put((idx, item))
    for _ in range(n_prefetch):
        src_q.put(None)

    task_q: "queue.Queue[Optional[Tuple[int, Dict[str, Any], Optional[Path], Optional[str]]]]" = queue.Queue(
        maxsize=max(2, min(6, n_prefetch + 1))
    )
    stop_ev = threading.Event()
    alive_pf = [n_prefetch]
    alive_lock = threading.Lock()

    def _prefetch_worker() -> None:
        try:
            with BilibiliClient(cookie=cfg.bilibili_cookie, delay=0.2, jitter=0.1) as bili:
                while not stop_ev.is_set():
                    job = src_q.get()
                    if job is None:
                        break
                    idx, item = job
                    bvid = str(item["bvid"])
                    page = int(item["page"])
                    cid = int(item.get("cid") or 0)
                    uid = uuid.uuid4().hex[:8]
                    m4a = tmp_root / f"{bvid}_p{page}_{uid}.m4a"
                    wav = tmp_root / f"{bvid}_p{page}_{uid}.wav"
                    err_msg: Optional[str] = None
                    try:
                        if not cid:
                            info = bili.get_video_info(bvid)
                            for p in info.pages:
                                if p.page == page:
                                    cid = p.cid
                                    break
                        if not cid:
                            raise RuntimeError(f"无法获取 cid: {bvid} P{page}")
                        last_e: Optional[Exception] = None
                        for attempt in range(3):
                            try:
                                urls = bili.get_audio_stream_urls(bvid, cid)
                                bili.download_stream_file(urls, m4a, bvid=bvid)
                                convert_to_16k_wav(m4a, wav)
                                last_e = None
                                break
                            except Exception as exc:
                                last_e = exc
                                m4a.unlink(missing_ok=True)
                                wav.unlink(missing_ok=True)
                                if attempt < 2:
                                    time.sleep(2.0 * (attempt + 1))
                        if last_e is not None:
                            raise last_e
                    except Exception as exc:
                        err_msg = str(exc)
                        wav.unlink(missing_ok=True)
                    finally:
                        m4a.unlink(missing_ok=True)
                    payload = (idx, item, None if err_msg else wav, err_msg)
                    pushed = False
                    while not stop_ev.is_set():
                        try:
                            task_q.put(payload, timeout=0.5)
                            pushed = True
                            break
                        except queue.Full:
                            continue
                    if not pushed:
                        wav.unlink(missing_ok=True)
                        break
        finally:
            with alive_lock:
                alive_pf[0] -= 1
                is_last = alive_pf[0] <= 0
            if is_last:
                while not stop_ev.is_set():
                    try:
                        task_q.put(None, timeout=0.5)
                        break
                    except queue.Full:
                        continue

    pf_threads = [threading.Thread(target=_prefetch_worker, daemon=True) for _ in range(n_prefetch)]
    for t in pf_threads:
        t.start()

    done = 0
    failed = 0
    lines_labeled = 0
    t_all = time.perf_counter()

    try:
        while True:
            pkt = task_q.get()
            if pkt is None:
                break
            idx, item, wav_path, err_msg = pkt
            bvid = str(item["bvid"])
            page = int(item["page"])
            up_name = str(item["up_name"])
            pub_date = str(item["pub_date"] or "")
            scene_type = str(item["scene_type"] or "unknown")
            title = str(item["title"] or "")

            if err_msg or wav_path is None:
                failed += 1
                emit(f"{shard_tag}[{idx}/{len(targets)}] 音频下载失败 {bvid} P{page}: {err_msg}")
                continue

            t0 = time.perf_counter()
            try:
                with db.session() as conn:
                    sub_rows = conn.execute(
                        """
                        SELECT id, start_sec, end_sec, content
                          FROM subtitles
                         WHERE bvid = ? AND page = ?
                         ORDER BY start_sec ASC, id ASC
                        """,
                        (bvid, page),
                    ).fetchall()
                    cur_vrow = (
                        conn.execute(
                            "SELECT * FROM videos WHERE bvid = ? AND page = ?",
                            (bvid, page),
                        ).fetchone()
                        if scene_type == "unknown"
                        else None
                    )
                subs = [(int(r["id"]), float(r["start_sec"]), float(r["end_sec"]), str(r["content"])) for r in sub_rows]
                if scene_type == "unknown" and cur_vrow is not None:
                    cur_vid = dict(cur_vrow)
                    latest_scene = str(cur_vid.get("scene_type") or "unknown")
                    if latest_scene != "unknown":
                        scene_type = latest_scene
                    elif int(cur_vid.get("scene_locked") or 0) == 0 and subs:
                        scene_res = classify_video_scene(
                            cur_vid,
                            [(s0, txt) for _, s0, _, txt in subs],
                            cfg.members,
                            fallback_solo=True,
                        )
                        if scene_res.new_scene_type != "unknown":
                            scene_type = scene_res.new_scene_type
                            db.update_scene_type(
                                bvid,
                                page,
                                scene_type,
                                confidence=scene_res.confidence,
                                reason=json.dumps(
                                    {
                                        "reasons": scene_res.reasons,
                                        "detected_other_members": scene_res.detected_members,
                                    },
                                    ensure_ascii=False,
                                ),
                                lock=False,
                            )
                extra_meta_raw = item.get("extra_meta")
                resolved_cands = active_candidates_for_video(
                    up_name=up_name,
                    pub_date=pub_date,
                    scene_type=scene_type,
                    title=title,
                    candidates=explicit_cands or None,
                    extra_meta=extra_meta_raw,
                )
                labeled = engine.identify_part_from_wav(
                    wav_path,
                    subs,
                    up_name=up_name,
                    pub_date=pub_date,
                    scene_type=scene_type,
                    title=title,
                    candidates=resolved_cands,
                )
                with db.session() as conn:
                    locked_ids = {
                        int(r["id"])
                        for r in conn.execute(
                            """
                            SELECT id
                              FROM subtitles
                             WHERE bvid = ? AND page = ?
                               AND speaker_name != '' AND speaker_conf >= ?
                            """,
                            (bvid, page, MANUAL_SPEAKER_CONF_THRESHOLD),
                        ).fetchall()
                    }
                    to_write = [
                        (sp, cf, sid)
                        for sid, sp, cf in labeled
                        if int(sid) not in locked_ids
                    ]
                    if to_write:
                        conn.executemany(
                            """
                            UPDATE subtitles
                               SET speaker_name = ?, speaker_conf = ?
                             WHERE id = ?
                               AND NOT (speaker_name != '' AND speaker_conf >= ?)
                            """,
                            [(sp, cf, sid, MANUAL_SPEAKER_CONF_THRESHOLD) for sp, cf, sid in to_write],
                        )
                    if explicit_cands:
                        cur_meta_row = conn.execute(
                            "SELECT extra_meta FROM videos WHERE bvid = ? AND page = ?",
                            (bvid, page),
                        ).fetchone()
                        meta_dict = _parse_extra_meta(
                            cur_meta_row["extra_meta"] if cur_meta_row else extra_meta_raw
                        )
                        meta_dict["voiceprint_candidates"] = list(explicit_cands)
                        conn.execute(
                            """
                            UPDATE videos
                               SET voiceprint_status = 'ok',
                                   extra_meta = ?,
                                   updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                             WHERE bvid = ? AND page = ?
                            """,
                            (json.dumps(meta_dict, ensure_ascii=False), bvid, page),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE videos
                               SET voiceprint_status = 'ok',
                                   updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                             WHERE bvid = ? AND page = ?
                            """,
                            (bvid, page),
                        )
                done += 1
                lines_labeled += len(labeled)
                dt = max(0.05, time.perf_counter() - t0)
                top_dist = Counter(sp for _, sp, _ in labeled if sp).most_common(4)
                dist_str = ", ".join(f"{k}:{v}" for k, v in top_dist)
                cand_tag = f", 候选={'+'.join(resolved_cands)}" if (explicit_cands or extract_extra_meta_candidates(extra_meta_raw)) else ""
                emit(
                    f"{shard_tag}[{idx}/{len(targets)}] 完成 {up_name} {bvid} P{page} "
                    f"({len(labeled)}行, {dt:.1f}s, {len(labeled)/dt:.0f}行/s{cand_tag}) | {dist_str}"
                )
            except Exception as exc:
                failed += 1
                emit(f"{shard_tag}[{idx}/{len(targets)}] 推理失败 {bvid} P{page}: {type(exc).__name__}: {exc}")
            finally:
                wav_path.unlink(missing_ok=True)
    finally:
        stop_ev.set()
        # 退出时立即清空队列中尚未消费的预取 WAV，杜绝中断遗留大文件
        while True:
            try:
                rem = task_q.get_nowait()
            except queue.Empty:
                break
            if rem and rem[2] is not None:
                try:
                    rem[2].unlink(missing_ok=True)
                except OSError:
                    pass
        for t in pf_threads:
            t.join(timeout=5)
        while True:
            try:
                rem = task_q.get_nowait()
            except queue.Empty:
                break
            if rem and rem[2] is not None:
                try:
                    rem[2].unlink(missing_ok=True)
                except OSError:
                    pass

    return {
        "targets": len(targets),
        "done": done,
        "failed": failed,
        "lines_labeled": lines_labeled,
        "device": engine.device,
        "backend": engine.backend,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
