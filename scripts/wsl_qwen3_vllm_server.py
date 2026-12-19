#!/usr/bin/env python3
"""WSL2 / Linux 本地 Qwen3-ASR vLLM 高速推理服务（零额外 Web 依赖，纯标准库 HTTP + 二进制 PCM）.

设计目标：
  1. 在 WSL2 (Ubuntu) 或 Linux 宿主机内用 vLLM 后端运行 Qwen3-ASR（CUDA Graphs + Continuous Batching + PagedAttention），
     把 GPU 利用率从 HF Eager 的 ~26% 拉升至 85%~95%，吞吐提升 4~8 倍；
  2. Windows 侧继续原生运行 B 站下载、FFmpeg、Silero VAD、SQLite WAL 落库、官方字幕融合与 Web 运维台，
     彻底规避 WSL2 跨 /mnt/e 访问 SQLite WAL 锁/损坏风险，也无需在 WSL2 重复装业务依赖；
  3. 拆解 vLLM ASR 与 ForcedAligner 两阶段批处理：
     - 阶段 1：整段视频的语音块大批量（64~128 块）一次性送入 vLLM Continuous Batching；
     - 阶段 2：仅对非空识别文本按长度分桶小批送入 Qwen3-ForcedAligner-0.6B，兼顾 12GB 显存安全与精准字级时间戳；
  4. 直接复用 E 盘已有 HuggingFace 缓存快照，零重复下载，零占用 C 盘。

启动示例（WSL2 内）：
  python3 scripts/wsl_qwen3_vllm_server.py \\
      --model Qwen/Qwen3-ASR-1.7B \\
      --aligner Qwen/Qwen3-ForcedAligner-0.6B \\
      --host 127.0.0.1 --port 18923
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import importlib.util
import inspect
import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 在导入 numpy / torch / vllm 前设定单进程与 OpenBLAS 线程上限，防止多余内存池与重复 CUDA 上下文。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import numpy as np

# 强制 vLLM V1 采用单进程内嵌 EngineCore，彻底消除：
#   1. 子进程复制 ~1.5~2GB Python/PyTorch/CUDA 内存；
#   2. 第二份 CUDA 上下文 (~450MB 显存 + ~2GB Windows WDDM 虚拟提交)；
#   3. ZMQ IPC 序列化开销与 EngineDeadError 孤儿僵死问题。
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

DEFAULT_QWEN3_MODEL = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_QWEN3_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_VLLM_PORT = 18923

MODEL_ALIASES: Dict[str, str] = {
    "1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-0.6b": "Qwen/Qwen3-ASR-0.6B",
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
}


def resolve_model_name(name: Optional[str]) -> str:
    raw = (name or "").strip()
    if not raw:
        return DEFAULT_QWEN3_MODEL
    return MODEL_ALIASES.get(raw.lower(), raw)


def resolve_local_hf_snapshot(repo_id: str, hf_home: Optional[Path] = None) -> Optional[Path]:
    """优先命中本地 HuggingFace 缓存目录中的完整模型快照，离线秒开."""
    if not repo_id:
        return None
    p = Path(repo_id)
    if p.exists():
        return p

    # 优先检查 WSL2 ext4 本地镜像目录 /opt/models（读取速度比 /mnt/e 9P 快 10 倍以上）
    ext4_mirror = Path("/opt/models") / repo_id.replace("/", "--")
    if (ext4_mirror / "config.json").is_file() and (
        any(ext4_mirror.glob("*.safetensors")) or any(ext4_mirror.glob("*.bin"))
    ):
        return ext4_mirror

    roots: List[Path] = []
    if hf_home is not None:
        roots.append(hf_home)
    env_hf = os.environ.get("HF_HOME", "").strip()
    if env_hf:
        roots.append(Path(env_hf))
    repo_root = Path(__file__).resolve().parent.parent
    roots.append(repo_root / "data" / "cache" / "huggingface")

    folder_name = "models--" + repo_id.replace("/", "--")
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        base = root / "hub" / folder_name
        snapshots_dir = base / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        candidates: List[Path] = []
        ref_main = base / "refs" / "main"
        if ref_main.is_file():
            try:
                rev = ref_main.read_text(encoding="utf-8").strip()
                if rev:
                    candidates.append(snapshots_dir / rev)
            except OSError:
                pass
        try:
            for snap in sorted(
                snapshots_dir.iterdir(),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            ):
                if snap.is_dir() and snap not in candidates:
                    candidates.append(snap)
        except OSError:
            pass
        for snap in candidates:
            if (snap / "config.json").is_file() and (
                any(snap.glob("*.safetensors")) or any(snap.glob("*.bin"))
            ):
                return snap
    return None


def patch_qwen3_audio_encoder_attention_mask() -> bool:
    """修补 qwen-asr 0.0.6 在非 FlashAttention2 下 ForcedAligner 遗漏 8s 窗口掩码的 Bug."""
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
        if "_prepare_attention_mask" in inspect.getsource(orig_forward):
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


def estimate_max_new_tokens(max_chunk_dur_sec: float, ceiling: int = 512) -> int:
    cap = max(64, int(ceiling))
    dur = max(0.0, float(max_chunk_dur_sec))
    return min(cap, max(64, int(dur * 9.0) + 40))


def build_aligner_batches(
    items: Sequence[Tuple[int, float]],
    *,
    max_items: int,
    budget_sec: float,
    max_len_ratio: float = 2.0,
) -> List[List[int]]:
    """按音频时长降序分桶，为 HF ForcedAligner 构造显存安全的小批索引."""
    if not items:
        return []
    ordered = sorted(items, key=lambda x: (-x[1], x[0]))
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max_dur = 0.0
    for idx, dur in ordered:
        d = max(0.1, float(dur))
        if not cur:
            cur = [idx]
            cur_max_dur = d
            continue
        next_len = len(cur) + 1
        if (
            next_len <= max(1, int(max_items))
            and (cur_max_dur * next_len) <= max(10.0, float(budget_sec))
            and (cur_max_dur / max(0.25, d)) <= max(1.1, float(max_len_ratio))
        ):
            cur.append(idx)
        else:
            batches.append(cur)
            cur = [idx]
            cur_max_dur = d
    if cur:
        batches.append(cur)
    return batches


def serialize_align_items(raw_ts: Any) -> Optional[List[List[Any]]]:
    if raw_ts is None:
        return None
    seq = getattr(raw_ts, "items", raw_ts)
    if not isinstance(seq, (list, tuple)):
        try:
            seq = list(seq)
        except TypeError:
            return None
    out: List[List[Any]] = []
    for it in seq:
        if isinstance(it, dict):
            txt = str(it.get("text", "") or "")
            st = float(it.get("start_time", it.get("start", 0.0)) or 0.0)
            ed = float(it.get("end_time", it.get("end", st)) or st)
        else:
            txt = str(getattr(it, "text", "") or "")
            st = float(getattr(it, "start_time", getattr(it, "start", 0.0)) or 0.0)
            ed = float(getattr(it, "end_time", getattr(it, "end", st)) or st)
        if txt:
            out.append([txt, round(st, 3), round(ed, 3)])
    return out


def _query_gpu_info_without_cuda_init() -> Tuple[str, Optional[float]]:
    """通过 nvidia-smi 查询 GPU 名称与总显存."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            first = out.splitlines()[0].split(",")
            name = first[0].strip()
            mem_mib = float(first[1].strip())
            return name, round(mem_mib / 1024.0, 2)
    except Exception:
        pass
    return "CUDA GPU", None


def _read_linux_mem_mb() -> Tuple[Optional[int], Optional[int]]:
    """零子进程读取 Linux /proc/meminfo，返回 (可用内存 MiB, 已用 Swap MiB)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    vals: Dict[str, int] = {}
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                vals[parts[0][:-1]] = int(parts[1])
        avail_mb = vals.get("MemAvailable", 0) // 1024 if "MemAvailable" in vals else None
        swap_total = vals.get("SwapTotal", 0)
        swap_free = vals.get("SwapFree", 0)
        swap_used_mb = max(0, (swap_total - swap_free) // 1024) if "SwapTotal" in vals else None
        return avail_mb, swap_used_mb
    except Exception:
        return None, None


def _query_gpu_mem_mb(torch_mod: Any = None) -> Tuple[Optional[int], Optional[int]]:
    """查询当前 GPU 已用/空闲显存（MiB），优先使用 torch.cuda.mem_get_info 零子进程开销."""
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                free_b, total_b = torch_mod.cuda.mem_get_info(0)
                used_b = max(0, total_b - free_b)
                return int(used_b // (1024 * 1024)), int(free_b // (1024 * 1024))
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        if out:
            parts = out.splitlines()[0].split(",")
            return int(float(parts[0].strip())), int(float(parts[1].strip()))
    except Exception:
        pass
    return None, None


def _trim_glibc_heap() -> None:
    """在 Linux 下主动归还 glibc malloc 空闲堆页给操作系统，防止长跑数千场后 RSS 虚高."""
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class _TeeLogger:
    """将标准输出同时写入滚动日志文件（上限 8MB，自动截断保留尾部），确保崩溃现场永久可追溯."""

    def __init__(self, stream: Any, log_path: Path, max_bytes: int = 8 * 1024 * 1024):
        self._stream = stream
        self._log_path = log_path
        self._max_bytes = max(256 * 1024, int(max_bytes))
        self._lock = threading.Lock()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self._log_path.open("a", encoding="utf-8", errors="replace")

    def write(self, data: str) -> int:
        with self._lock:
            n = self._stream.write(data)
            try:
                self._fp.write(data)
                if self._fp.tell() > self._max_bytes:
                    self._rotate()
            except Exception:
                pass
            return n

    def _rotate(self) -> None:
        try:
            self._fp.flush()
            self._fp.close()
            backup = self._log_path.with_suffix(self._log_path.suffix + ".prev")
            try:
                if backup.exists():
                    backup.unlink()
            except OSError:
                pass
            try:
                self._log_path.replace(backup)
            except OSError:
                pass
            self._fp = self._log_path.open("a", encoding="utf-8", errors="replace")
        except Exception:
            pass

    def flush(self) -> None:
        with self._lock:
            try:
                self._stream.flush()
            except Exception:
                pass
            try:
                self._fp.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self._stream.fileno()


def _is_cuda_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cudaerrormemoryallocation" in msg
        or type(exc).__name__ == "OutOfMemoryError"
    )


def _is_fatal_engine_error(exc: Exception) -> bool:
    if _is_cuda_oom_error(exc):
        return True
    err_msg = str(exc)
    return any(
        k in err_msg
        for k in (
            "EngineDeadError",
            "EngineCore",
            "CUDA error",
            "cudaError",
            "device-side assert",
            "illegal memory access",
            "CUBLAS_STATUS",
        )
    )


class Qwen3VllmRunner:
    """持有单进程 vLLM Qwen3-ASR + GPU 常驻 ForcedAligner 并执行线程安全的两阶段大批量推理."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_QWEN3_MODEL,
        aligner_model_name: Optional[str] = DEFAULT_QWEN3_ALIGNER,
        hf_home: Optional[Path] = None,
        gpu_memory_utilization: Optional[float] = None,
        max_model_len: int = 2048,
        max_inference_batch_size: int = 128,
        max_new_tokens: int = 512,
        aligner_max_batch: Optional[int] = None,
        aligner_budget_sec: Optional[float] = None,
        enforce_eager: bool = False,
        sleep_relay: Optional[bool] = None,
        _model_instance: Any = None,
    ):
        self.model_name = resolve_model_name(model_name)
        eff_aligner = (aligner_model_name or "").strip()
        self.aligner_model_name = (
            eff_aligner if (eff_aligner and eff_aligner.lower() != "none") else None
        )
        self.max_model_len = max(512, int(max_model_len))
        self.max_inference_batch_size = max(1, int(max_inference_batch_size))
        self.max_new_tokens = max(128, int(max_new_tokens))
        self._lock = threading.Lock()
        self._torch: Any = None
        self._aligner: Any = None
        self.sleep_relay: bool = False
        self.vram_gb: Optional[float] = None
        self.device_name: str = "unknown"
        self.started_at: float = time.time()
        self.requests_completed: int = 0
        self.total_chunks_processed: int = 0
        self.last_request_at: Optional[float] = None
        self.mode: str = "single_proc_gpu_resident"

        if _model_instance is not None:
            self._model = _model_instance
            self._aligner = getattr(_model_instance, "forced_aligner", None)
            self.gpu_memory_utilization = float(gpu_memory_utilization or 0.48)
            self.aligner_max_batch = int(aligner_max_batch or 6)
            self.aligner_budget_sec = float(aligner_budget_sec or 60.0)
            return

        import torch
        from qwen_asr import Qwen3ASRModel

        self._torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到可用 CUDA GPU！请确认 WSL2 已正确直通 NVIDIA 驱动（nvidia-smi 可见显卡）。")

        props = torch.cuda.get_device_properties(0)
        self.vram_gb = round(props.total_memory / (1024**3), 2)
        self.device_name = props.name

        # 单进程模式（VLLM_ENABLE_V1_MULTIPROCESSING=0）下，Aligner 与 vLLM 共享唯一 CUDA 上下文：
        # 12GB 卡（RTX 5070 Ti）完全可以直接 GPU 双模型常驻，彻底避免 sleep_relay 反复 to('cpu') 分配 1.7GB
        # 匿名内存撑爆 WSL2 6GB RAM + 2GB Swap，同时吞吐从 ~110x 提升至 ~200x！
        # 仅在显存 <= 9GB 或显式传 --sleep-relay 时才启用显存接力。
        if sleep_relay is None:
            self.sleep_relay = bool(self.aligner_model_name and self.vram_gb <= 9.0)
        else:
            self.sleep_relay = bool(sleep_relay and self.aligner_model_name)

        if aligner_max_batch is None or aligner_budget_sec is None:
            if self.vram_gb <= 13.5:
                self.aligner_max_batch = int(aligner_max_batch or 6)
                self.aligner_budget_sec = float(aligner_budget_sec or 60.0)
            elif self.vram_gb <= 18.0:
                self.aligner_max_batch = int(aligner_max_batch or 12)
                self.aligner_budget_sec = float(aligner_budget_sec or 120.0)
            else:
                self.aligner_max_batch = int(aligner_max_batch or 16)
                self.aligner_budget_sec = float(aligner_budget_sec or 180.0)
        else:
            self.aligner_max_batch = int(aligner_max_batch)
            self.aligner_budget_sec = float(aligner_budget_sec)

        asr_local = resolve_local_hf_snapshot(self.model_name, hf_home=hf_home)
        model_source = str(asr_local) if asr_local is not None else self.model_name
        has_fa2 = importlib.util.find_spec("flash_attn") is not None
        aligner_attn = "flash_attention_2" if has_fa2 else "sdpa"

        t0 = time.perf_counter()

        # 1) 先在唯一 CUDA 上下文中加载 GPU 常驻 ForcedAligner，使 vLLM 启动时能精确感知剩余可用显存
        if self.aligner_model_name and not self.sleep_relay:
            from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner

            patch_qwen3_audio_encoder_attention_mask()
            aligner_local = resolve_local_hf_snapshot(self.aligner_model_name, hf_home=hf_home)
            aligner_source = str(aligner_local) if aligner_local is not None else self.aligner_model_name
            al_kwargs: Dict[str, Any] = {
                "dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                "device_map": "cuda:0",
                "attn_implementation": aligner_attn,
            }
            if aligner_local is not None:
                al_kwargs["local_files_only"] = True
            try:
                self._aligner = Qwen3ForcedAligner.from_pretrained(aligner_source, **al_kwargs)
            except Exception:
                al_kwargs.pop("attn_implementation", None)
                self._aligner = Qwen3ForcedAligner.from_pretrained(aligner_source, **al_kwargs)
            gc.collect()
            torch.cuda.empty_cache()

        # 2) 按当前实际剩余显存动态校验 gpu_memory_utilization，避免桌面软件占用多时启动直接失败
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gb = free_b / (1024**3)
        total_gb = total_b / (1024**3)

        if gpu_memory_utilization is None:
            if self.vram_gb <= 13.5:
                # 12GB 卡（单进程 + GPU 常驻 Aligner）：0.56 将 KV 缓存扩至 ~1.7GiB 充分释放并发，且下方 max_safe_util 会按实时空闲显存自动兜底
                gpu_memory_utilization = 0.56 if self.aligner_model_name else 0.64
            elif self.vram_gb <= 18.0:
                gpu_memory_utilization = 0.60 if self.aligner_model_name else 0.76
            else:
                gpu_memory_utilization = 0.72 if self.aligner_model_name else 0.85

        eff_util = float(gpu_memory_utilization)
        # 预留至少 1.35GiB 给编码器激活与 Aligner 前向，若桌面占用过高则自动下调上限确保可启动
        max_safe_util = round(max(0.38, (free_gb - 1.35) / max(1.0, total_gb)), 2)
        if eff_util > max_safe_util:
            print(
                f"[vLLM] 当前可用显存 {free_gb:.2f}/{total_gb:.2f}GB，自动将 gpu_memory_utilization "
                f"从 {eff_util:.2f} 安全下调至 {max_safe_util:.2f}（保留 >=1.35GB 推理余量）。",
                flush=True,
            )
            eff_util = max_safe_util
        self.gpu_memory_utilization = eff_util

        llm_kwargs: Dict[str, Any] = {
            "model": model_source,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "max_num_batched_tokens": 4096 if self.vram_gb <= 13.5 else 8192,
            "max_num_seqs": min(64, self.max_inference_batch_size) if self.vram_gb <= 13.5 else min(128, self.max_inference_batch_size),
            # 语音批量回填每条音频块均为一次性唯一输入：关闭 4GB 默认多模态特征缓存、前缀缓存与 CPU swap，
            # 彻底消除 WSL2 内存暴涨与 Swap 耗尽导致 OOM 强杀。
            "swap_space": 0,
            "mm_processor_cache_gb": 0,
            "enable_prefix_caching": False,
            "max_inference_batch_size": self.max_inference_batch_size,
            "max_new_tokens": self.max_new_tokens,
            "dtype": "bfloat16",
            "compilation_config": {"inductor_compile_config": {"benchmark_combo_kernel": False}},
        }
        if self.sleep_relay:
            llm_kwargs["enable_sleep_mode"] = True
        if enforce_eager:
            llm_kwargs["enforce_eager"] = True

        self.mode = (
            "sleep_relay"
            if self.sleep_relay
            else ("single_proc_gpu_resident" if self.aligner_model_name else "single_proc_asr_only")
        )
        relay_tag = (
            "sleep_relay(显存接力)"
            if self.sleep_relay
            else ("单进程GPU双常驻" if self.aligner_model_name else "none")
        )
        print(
            f"[vLLM] 正在加载 {self.model_name} (source={model_source}) | "
            f"GPU={self.device_name} ({self.vram_gb}GB, free={free_gb:.2f}GB) | "
            f"gpu_mem_util={self.gpu_memory_utilization:.2f}, max_model_len={self.max_model_len}, "
            f"max_batch={self.max_inference_batch_size} | "
            f"aligner={self.aligner_model_name or 'none'} ({relay_tag}, max={self.aligner_max_batch}/{self.aligner_budget_sec:.0f}s)...",
            flush=True,
        )
        self._model = Qwen3ASRModel.LLM(**llm_kwargs)

        if self.aligner_model_name and self.sleep_relay:
            from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner

            patch_qwen3_audio_encoder_attention_mask()
            aligner_local = resolve_local_hf_snapshot(self.aligner_model_name, hf_home=hf_home)
            aligner_source = str(aligner_local) if aligner_local is not None else self.aligner_model_name
            al_kwargs = {
                "dtype": torch.bfloat16,
                "low_cpu_mem_usage": False,
                "attn_implementation": aligner_attn,
            }
            if aligner_local is not None:
                al_kwargs["local_files_only"] = True
            try:
                self._aligner = Qwen3ForcedAligner.from_pretrained(aligner_source, **al_kwargs)
            except Exception:
                al_kwargs.pop("attn_implementation", None)
                self._aligner = Qwen3ForcedAligner.from_pretrained(aligner_source, **al_kwargs)

        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        _trim_glibc_heap()
        vram_used, vram_free = _query_gpu_mem_mb(torch)
        ram_avail, swap_used = _read_linux_mem_mb()
        print(
            f"[vLLM] 模型加载完成！耗时 {time.perf_counter() - t0:.1f}s | "
            f"VRAM={vram_used}MB(free={vram_free}MB) | WSL_RAM_avail={ram_avail}MB Swap={swap_used}MB | 等待推理请求...",
            flush=True,
        )

    def shutdown(self) -> None:
        """优雅释放分布式通信组与显存，避免退出时 NCCL 泄漏告警."""
        if self._torch is not None:
            try:
                dist = getattr(self._torch, "distributed", None)
                if dist is not None and dist.is_available() and dist.is_initialized():
                    dist.destroy_process_group()
            except Exception:
                pass
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass

    def health_info(self) -> Dict[str, Any]:
        vram_used, vram_free = _query_gpu_mem_mb(self._torch)
        ram_avail, swap_used = _read_linux_mem_mb()
        return {
            "ok": True,
            "backend": "vllm",
            "mode": self.mode,
            "model_name": self.model_name,
            "aligner_model_name": self.aligner_model_name,
            "word_timestamps": bool(self.aligner_model_name),
            "device_name": self.device_name,
            "vram_gb": self.vram_gb,
            "vram_used_mb": vram_used,
            "vram_free_mb": vram_free,
            "wsl_ram_avail_mb": ram_avail,
            "wsl_swap_used_mb": swap_used,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "max_inference_batch_size": self.max_inference_batch_size,
            "aligner_max_batch": self.aligner_max_batch,
            "aligner_budget_sec": self.aligner_budget_sec,
            "uptime_sec": round(max(0.0, time.time() - self.started_at), 1),
            "requests_completed": self.requests_completed,
            "total_chunks_processed": self.total_chunks_processed,
        }

    def _align_micro_batch(
        self,
        aligner: Any,
        b_idxs: List[int],
        wavs: List[np.ndarray],
        out_rows: List[Dict[str, Any]],
        *,
        sample_rate: int,
        language: Optional[str],
    ) -> None:
        """执行单个 ForcedAligner 微批，若极端超长段触发显存不足自动折半重试."""
        if not b_idxs:
            return
        a_batch = [(wavs[i], sample_rate) for i in b_idxs]
        t_batch = [out_rows[i]["text"] for i in b_idxs]
        l_batch = [out_rows[i]["language"] or (language or "Chinese") for i in b_idxs]
        try:
            if self._torch is not None:
                with self._torch.inference_mode():
                    aligned = aligner.align(audio=a_batch, text=t_batch, language=l_batch)
            else:
                aligned = aligner.align(audio=a_batch, text=t_batch, language=l_batch)
        except Exception as exc:
            if len(b_idxs) > 1 and _is_cuda_oom_error(exc):
                if self._torch is not None:
                    try:
                        self._torch.cuda.empty_cache()
                    except Exception:
                        pass
                mid = len(b_idxs) // 2
                self._align_micro_batch(
                    aligner, b_idxs[:mid], wavs, out_rows, sample_rate=sample_rate, language=language
                )
                self._align_micro_batch(
                    aligner, b_idxs[mid:], wavs, out_rows, sample_rate=sample_rate, language=language
                )
                return
            raise

        for i, al in zip(b_idxs, aligned):
            out_rows[i]["time_stamps"] = serialize_align_items(al)

    def transcribe_chunks(
        self,
        wavs: List[np.ndarray],
        *,
        sample_rate: int = 16000,
        context: str = "",
        language: Optional[str] = "Chinese",
        return_time_stamps: bool = True,
        max_new_tokens: Optional[int] = None,
        durations: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        n = len(wavs)
        if n == 0:
            return {"results": [], "timing": {"asr_sec": 0.0, "align_sec": 0.0, "total_sec": 0.0}}

        use_ts = bool(return_time_stamps and self.aligner_model_name and self._aligner is not None)
        durs = (
            [float(d) for d in durations]
            if durations and len(durations) == n
            else [len(w) / float(sample_rate) for w in wavs]
        )
        eff_max_tokens = estimate_max_new_tokens(
            max(durs) if durs else 30.0,
            ceiling=int(max_new_tokens or self.max_new_tokens),
        )

        with self._lock:
            t_all = time.perf_counter()
            sp = getattr(self._model, "sampling_params", None)
            prev_max_tok = getattr(sp, "max_tokens", None) if sp is not None else None
            try:
                if sp is not None:
                    sp.max_tokens = eff_max_tokens
                t_asr0 = time.perf_counter()
                audio_inputs = [(w, sample_rate) for w in wavs]
                asr_results = self._model.transcribe(
                    audio=audio_inputs,
                    context=[context] * n if context else "",
                    language=[language] * n if language else None,
                    return_time_stamps=False,
                )
                asr_sec = time.perf_counter() - t_asr0
            finally:
                if sp is not None and prev_max_tok is not None:
                    sp.max_tokens = prev_max_tok

            if not isinstance(asr_results, (list, tuple)):
                asr_results = [asr_results]

            out_rows: List[Dict[str, Any]] = []
            align_candidates: List[Tuple[int, float]] = []
            for i, res in enumerate(asr_results):
                lang_str = str(getattr(res, "language", "") or (language or ""))
                txt_str = str(getattr(res, "text", "") or "")
                out_rows.append({"language": lang_str, "text": txt_str, "time_stamps": None})
                if use_ts and txt_str.strip():
                    align_candidates.append((i, durs[i]))

            align_sec = 0.0
            if use_ts and align_candidates:
                t_al0 = time.perf_counter()
                aligner = self._aligner
                batches = build_aligner_batches(
                    align_candidates,
                    max_items=self.aligner_max_batch,
                    budget_sec=self.aligner_budget_sec,
                )
                slept = False
                moved_to_gpu = False
                try:
                    if self.sleep_relay:
                        self._model.model.sleep(level=1)
                        slept = True
                        aligner.model.to("cuda:0")
                        aligner.device = self._torch.device("cuda:0")
                        moved_to_gpu = True
                    for b_idxs in batches:
                        self._align_micro_batch(
                            aligner,
                            b_idxs,
                            wavs,
                            out_rows,
                            sample_rate=sample_rate,
                            language=language,
                        )
                finally:
                    if moved_to_gpu:
                        try:
                            aligner.model.to("cpu")
                            aligner.device = self._torch.device("cpu")
                        except Exception:
                            traceback.print_exc()
                    if self._torch is not None:
                        try:
                            self._torch.cuda.empty_cache()
                        except Exception:
                            pass
                    if slept:
                        self._model.model.wake_up()
                align_sec = time.perf_counter() - t_al0
            elif self._torch is not None:
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass

            self.requests_completed += 1
            self.total_chunks_processed += n
            self.last_request_at = time.time()

            # 定期释放临时 Python/glibc 堆碎片，保证连续跑数百/数千场零内存泄漏
            if self.requests_completed % 3 == 0:
                gc.collect()
                _trim_glibc_heap()

            total_sec = time.perf_counter() - t_all
            total_audio_sec = sum(durs)
            rtf = (total_audio_sec / total_sec) if total_sec > 0 else 0.0
            vram_used, _ = _query_gpu_mem_mb(self._torch)
            ram_avail, swap_used = _read_linux_mem_mb()
            mem_tag = (
                f" | VRAM {vram_used}MB | RAM余{ram_avail}MB/Swap{swap_used}MB"
                if (vram_used is not None and ram_avail is not None)
                else ""
            )
            print(
                f"[vLLM] 批次 #{self.requests_completed} 完成: {n} 块 ({total_audio_sec:.1f}s 音频) | "
                f"ASR {asr_sec:.2f}s + Aligner {align_sec:.2f}s = {total_sec:.2f}s ({rtf:.1f}x){mem_tag}",
                flush=True,
            )
            return {
                "results": out_rows,
                "timing": {
                    "asr_sec": round(asr_sec, 3),
                    "align_sec": round(align_sec, 3),
                    "total_sec": round(total_sec, 3),
                    "audio_sec": round(total_audio_sec, 3),
                    "rtf": round(rtf, 2),
                },
            }


def decode_transcribe_payload(raw_body: bytes) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    """解析二进制帧: [4B header_len][UTF-8 JSON header][连续 int16/float32 PCM]."""
    if len(raw_body) < 4:
        raise ValueError("请求体过短，缺少 4 字节头部长度")
    (header_len,) = struct.unpack("<I", raw_body[:4])
    if header_len <= 0 or (4 + header_len) > len(raw_body):
        raise ValueError(f"非法的头部长度: {header_len} (总字节={len(raw_body)})")
    meta = json.loads(raw_body[4 : 4 + header_len].decode("utf-8"))
    pcm_bytes = memoryview(raw_body)[4 + header_len :]
    dtype_name = str(meta.get("dtype", "int16")).lower()
    lengths = [int(x) for x in meta.get("chunk_lengths", [])]

    if dtype_name == "int16":
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32767.0
    elif dtype_name == "float32":
        arr = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
    else:
        raise ValueError(f"不支持的 PCM dtype: {dtype_name}")

    expected = sum(lengths)
    if len(arr) != expected:
        raise ValueError(f"PCM 样本数不匹配: 期望 {expected}, 实际 {len(arr)}")

    wavs: List[np.ndarray] = []
    pos = 0
    for ln in lengths:
        wavs.append(np.ascontiguousarray(arr[pos : pos + ln], dtype=np.float32))
        pos += ln
    return meta, wavs


def make_handler(runner: Qwen3VllmRunner):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.close_connection = True
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] == "/health":
                self._send_json(200, runner.health_info())
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/transcribe_chunks":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_len) if content_len > 0 else b""
                meta, wavs = decode_transcribe_payload(raw)
                # 立即释放原始 50MB+ HTTP 字节缓冲，降低推理期间峰值内存占用
                del raw
                resp = runner.transcribe_chunks(
                    wavs,
                    sample_rate=int(meta.get("sample_rate", 16000)),
                    context=str(meta.get("context", "") or ""),
                    language=meta.get("language"),
                    return_time_stamps=bool(meta.get("return_time_stamps", True)),
                    max_new_tokens=meta.get("max_new_tokens"),
                    durations=meta.get("chunk_durations"),
                )
                del wavs
                self._send_json(200, resp)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                print("[vLLM] 客户端已提前断开连接，本次请求结果已丢弃。", flush=True)
            except Exception as exc:
                traceback.print_exc()
                if runner._torch is not None and _is_cuda_oom_error(exc):
                    try:
                        runner._torch.cuda.empty_cache()
                    except Exception:
                        pass
                err_msg = str(exc)
                is_fatal = _is_fatal_engine_error(exc)
                self._send_json(503 if is_fatal else 500, {"error": err_msg, "fatal": is_fatal})
                if is_fatal:
                    print("[vLLM] 检测到不可恢复的 CUDA/OOM/Engine 异常，退出进程交由守护脚本自动重启自愈...", flush=True)
                    threading.Timer(0.2, lambda: os._exit(99)).start()

    return Handler


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 16


def main() -> int:
    parser = argparse.ArgumentParser(description="WSL2/Linux Qwen3-ASR vLLM 高速推理服务")
    parser.add_argument("--model", default=DEFAULT_QWEN3_MODEL, help="Qwen3-ASR 模型（默认 Qwen/Qwen3-ASR-1.7B，支持 1.7b/0.6b）")
    parser.add_argument("--aligner", default=DEFAULT_QWEN3_ALIGNER, help="ForcedAligner 模型（传 none 关闭）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，WSL2 自动转发到 Windows localhost）")
    parser.add_argument("--port", type=int, default=DEFAULT_VLLM_PORT, help=f"监听端口（默认 {DEFAULT_VLLM_PORT}）")
    parser.add_argument("--hf-home", default=None, help="HuggingFace 缓存目录（默认复用项目 data/cache/huggingface）")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None, help="vLLM 显存占用上限（12GB 单进程双常驻默认 0.56）")
    parser.add_argument("--max-model-len", type=int, default=2048, help="vLLM 上下文长度上限（默认 2048）")
    parser.add_argument("--max-batch-size", type=int, default=128, help="单次送入 vLLM 的最大并发块数（默认 128）")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="单块最大生成 token 数（默认 512）")
    parser.add_argument("--aligner-max-batch", type=int, default=None, help="ForcedAligner 微批条数上限")
    parser.add_argument("--aligner-budget-sec", type=float, default=None, help="ForcedAligner 微批音频时长预算（秒）")
    parser.add_argument("--sleep-relay", action="store_true", help="强制开启显存接力模式（仅 <=9GB 显卡需要，12GB+ 推荐默认双常驻）")
    parser.add_argument("--enforce-eager", action="store_true", help="关闭 CUDA Graphs（仅排错时使用）")
    parser.add_argument("--log-file", default=None, help="可选滚动日志落盘路径（默认不额外落盘）")
    args = parser.parse_args()

    if args.log_file:
        lp = Path(args.log_file)
        sys.stdout = _TeeLogger(sys.stdout, lp)  # type: ignore[assignment]
        sys.stderr = _TeeLogger(sys.stderr, lp)  # type: ignore[assignment]

    hf_home = Path(args.hf_home) if args.hf_home else None
    if hf_home is not None:
        os.environ["HF_HOME"] = str(hf_home)

    runner = Qwen3VllmRunner(
        model_name=args.model,
        aligner_model_name=args.aligner,
        hf_home=hf_home,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_inference_batch_size=args.max_batch_size,
        max_new_tokens=args.max_new_tokens,
        aligner_max_batch=args.aligner_max_batch,
        aligner_budget_sec=args.aligner_budget_sec,
        enforce_eager=args.enforce_eager,
        sleep_relay=True if args.sleep_relay else None,
    )
    server = _ReusableThreadingHTTPServer((args.host, args.port), make_handler(runner))

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"\n[vLLM] 收到信号 {signum}，正在优雅关闭服务...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    print(f"[vLLM] 服务已就绪: http://{args.host}:{args.port} (健康检查 /health)", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n[vLLM] 收到中断信号，正在关闭服务...", flush=True)
    finally:
        server.server_close()
        runner.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
