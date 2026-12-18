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
import gc
import importlib.util
import inspect
import json
import os
import struct
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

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
    """通过 nvidia-smi 查询 GPU 名称与总显存，避免在 vLLM spawn 前污染父进程 CUDA 上下文（省 ~350MB 显存）."""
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


class Qwen3VllmRunner:
    """持有 vLLM Qwen3-ASR + HF ForcedAligner 并执行线程安全的两阶段大批量推理."""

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

        if _model_instance is not None:
            self._model = _model_instance
            self._aligner = getattr(_model_instance, "forced_aligner", None)
            self.gpu_memory_utilization = float(gpu_memory_utilization or 0.62)
            self.aligner_max_batch = int(aligner_max_batch or 8)
            self.aligner_budget_sec = float(aligner_budget_sec or 80.0)
            return

        from qwen_asr import Qwen3ASRModel

        # 通过 nvidia-smi 查询显存，避免在 vLLM spawn 前过早初始化父进程 CUDA 上下文
        self.device_name, self.vram_gb = _query_gpu_info_without_cuda_init()
        if self.vram_gb is None:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("未检测到可用 CUDA GPU！请确认 WSL2 已正确直通 NVIDIA 驱动（nvidia-smi 可见显卡）。")
            props = torch.cuda.get_device_properties(0)
            self.vram_gb = round(props.total_memory / (1024**3), 2)
            self.device_name = props.name

        # <=16GB 显卡同时启用 ForcedAligner 时，自动开启 sleep_relay（vLLM 跑完 sleep(1) 11ms 释放 KV Cache ->
        # ForcedAligner 从 CPU 移到 GPU 高速对齐再移回 CPU -> wake_up() 10ms），彻底杜绝 12GB 卡 OOM/WDDM 换页！
        self.sleep_relay = bool(self.aligner_model_name and (self.vram_gb or 12.0) <= 16.5)

        if gpu_memory_utilization is None:
            if self.aligner_model_name and not self.sleep_relay:
                gpu_memory_utilization = 0.72
            elif self.vram_gb <= 13.5:
                # 12GB 卡（RTX 5070 Ti）：0.55 + max_num_batched_tokens=2048 + max_split_size_mb:128，
                # 既保留 ~1.5GiB KV Cache 稳跑 ~200x，又彻底杜绝缓存池膨胀到 11.88GiB 触发 WDDM CUDA 未知错误。
                gpu_memory_utilization = 0.55
            else:
                gpu_memory_utilization = 0.80
        self.gpu_memory_utilization = float(gpu_memory_utilization)

        if aligner_max_batch is None or aligner_budget_sec is None:
            if self.vram_gb <= 13.5:
                self.aligner_max_batch = int(aligner_max_batch or 8)
                self.aligner_budget_sec = float(aligner_budget_sec or 80.0)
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

        llm_kwargs: Dict[str, Any] = {
            "model": model_source,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "max_num_batched_tokens": 2048 if (self.vram_gb or 12.0) <= 13.5 else 8192,
            "max_num_seqs": min(64, self.max_inference_batch_size) if (self.vram_gb or 12.0) <= 13.5 else min(128, self.max_inference_batch_size),
            "swap_space": 1,
            "max_inference_batch_size": self.max_inference_batch_size,
            "max_new_tokens": self.max_new_tokens,
            "dtype": "bfloat16",
            "compilation_config": {"inductor_compile_config": {"benchmark_combo_kernel": False}},
        }
        if self.sleep_relay:
            llm_kwargs["enable_sleep_mode"] = True
        if enforce_eager:
            llm_kwargs["enforce_eager"] = True

        # 大显存卡（>16.5GB）常驻双模型；12GB 卡走 sleep_relay，Aligner 先加载到 CPU，推理时毫秒接力上 GPU
        if self.aligner_model_name and not self.sleep_relay:
            import torch
            self._torch = torch
            patch_qwen3_audio_encoder_attention_mask()
            aligner_local = resolve_local_hf_snapshot(self.aligner_model_name, hf_home=hf_home)
            aligner_source = str(aligner_local) if aligner_local is not None else self.aligner_model_name
            aligner_kwargs: Dict[str, Any] = {
                "dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                "device_map": "cuda:0",
                "attn_implementation": aligner_attn,
            }
            if aligner_local is not None:
                aligner_kwargs["local_files_only"] = True
            llm_kwargs["forced_aligner"] = aligner_source
            llm_kwargs["forced_aligner_kwargs"] = aligner_kwargs

        relay_tag = "sleep_relay(显存接力)" if self.sleep_relay else ("gpu常驻" if self.aligner_model_name else "none")
        print(
            f"[vLLM] 正在加载 {self.model_name} (source={model_source}) | "
            f"GPU={self.device_name} ({self.vram_gb}GB) | "
            f"gpu_mem_util={self.gpu_memory_utilization:.2f}, max_model_len={self.max_model_len}, "
            f"max_batch={self.max_inference_batch_size} | "
            f"aligner={self.aligner_model_name or 'none'} ({relay_tag})...",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            self._model = Qwen3ASRModel.LLM(**llm_kwargs)
        except Exception as exc:
            if (
                isinstance(llm_kwargs.get("forced_aligner_kwargs"), dict)
                and "attn_implementation" in str(exc)
            ):
                llm_kwargs["forced_aligner_kwargs"].pop("attn_implementation", None)
                self._model = Qwen3ASRModel.LLM(**llm_kwargs)
            else:
                raise

        if self.aligner_model_name and self.sleep_relay:
            import torch
            from qwen_asr.inference.qwen3_forced_aligner import Qwen3ForcedAligner

            self._torch = torch
            patch_qwen3_audio_encoder_attention_mask()
            aligner_local = resolve_local_hf_snapshot(self.aligner_model_name, hf_home=hf_home)
            aligner_source = str(aligner_local) if aligner_local is not None else self.aligner_model_name
            al_kwargs: Dict[str, Any] = {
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
        else:
            self._aligner = getattr(self._model, "forced_aligner", None)

        gc.collect()
        if self._torch is not None:
            try:
                self._torch.cuda.empty_cache()
            except Exception:
                pass
        print(f"[vLLM] 模型加载完成！耗时 {time.perf_counter() - t0:.1f}s，等待推理请求...", flush=True)

    def health_info(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "backend": "vllm",
            "model_name": self.model_name,
            "aligner_model_name": self.aligner_model_name,
            "word_timestamps": bool(self.aligner_model_name),
            "device_name": self.device_name,
            "vram_gb": self.vram_gb,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "max_inference_batch_size": self.max_inference_batch_size,
            "aligner_max_batch": self.aligner_max_batch,
            "aligner_budget_sec": self.aligner_budget_sec,
        }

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
                        a_batch = [(wavs[i], sample_rate) for i in b_idxs]
                        t_batch = [out_rows[i]["text"] for i in b_idxs]
                        l_batch = [out_rows[i]["language"] or (language or "Chinese") for i in b_idxs]
                        if self._torch is not None:
                            with self._torch.inference_mode():
                                aligned = aligner.align(audio=a_batch, text=t_batch, language=l_batch)
                        else:
                            aligned = aligner.align(audio=a_batch, text=t_batch, language=l_batch)
                        for i, al in zip(b_idxs, aligned):
                            out_rows[i]["time_stamps"] = serialize_align_items(al)
                finally:
                    if moved_to_gpu:
                        aligner.model.to("cpu")
                        aligner.device = self._torch.device("cpu")
                    if self._torch is not None:
                        try:
                            self._torch.cuda.empty_cache()
                        except Exception:
                            pass
                    if slept:
                        self._model.model.wake_up()
                align_sec = time.perf_counter() - t_al0

            total_sec = time.perf_counter() - t_all
            total_audio_sec = sum(durs)
            rtf = (total_audio_sec / total_sec) if total_sec > 0 else 0.0
            print(
                f"[vLLM] 批次完成: {n} 块 ({total_audio_sec:.1f}s 音频) | "
                f"ASR {asr_sec:.2f}s + Aligner {align_sec:.2f}s = {total_sec:.2f}s ({rtf:.1f}x)",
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
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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
                resp = runner.transcribe_chunks(
                    wavs,
                    sample_rate=int(meta.get("sample_rate", 16000)),
                    context=str(meta.get("context", "") or ""),
                    language=meta.get("language"),
                    return_time_stamps=bool(meta.get("return_time_stamps", True)),
                    max_new_tokens=meta.get("max_new_tokens"),
                    durations=meta.get("chunk_durations"),
                )
                self._send_json(200, resp)
            except Exception as exc:
                traceback.print_exc()
                err_msg = str(exc)
                is_fatal = any(
                    k in err_msg
                    for k in ("EngineDeadError", "EngineCore", "CUDA error", "cudaError", "device-side assert")
                )
                self._send_json(503 if is_fatal else 500, {"error": err_msg, "fatal": is_fatal})
                if is_fatal:
                    print("[vLLM] 检测到不可恢复的 EngineCore/CUDA 异常，退出进程交由守护脚本自动重启自愈...", flush=True)
                    threading.Timer(0.2, lambda: os._exit(99)).start()

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="WSL2/Linux Qwen3-ASR vLLM 高速推理服务")
    parser.add_argument("--model", default=DEFAULT_QWEN3_MODEL, help="Qwen3-ASR 模型（默认 Qwen/Qwen3-ASR-1.7B，支持 1.7b/0.6b）")
    parser.add_argument("--aligner", default=DEFAULT_QWEN3_ALIGNER, help="ForcedAligner 模型（传 none 关闭）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，WSL2 自动转发到 Windows localhost）")
    parser.add_argument("--port", type=int, default=DEFAULT_VLLM_PORT, help=f"监听端口（默认 {DEFAULT_VLLM_PORT}）")
    parser.add_argument("--hf-home", default=None, help="HuggingFace 缓存目录（默认复用项目 data/cache/huggingface）")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None, help="vLLM 显存占用上限（12GB 卡配 aligner 默认 0.58）")
    parser.add_argument("--max-model-len", type=int, default=2048, help="vLLM 上下文长度上限（默认 2048）")
    parser.add_argument("--max-batch-size", type=int, default=128, help="单次送入 vLLM 的最大并发块数（默认 128）")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="单块最大生成 token 数（默认 512）")
    parser.add_argument("--aligner-max-batch", type=int, default=None, help="ForcedAligner 微批条数上限")
    parser.add_argument("--aligner-budget-sec", type=float, default=None, help="ForcedAligner 微批音频时长预算（秒）")
    parser.add_argument("--enforce-eager", action="store_true", help="关闭 CUDA Graphs（仅排错时使用）")
    args = parser.parse_args()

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
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runner))
    server.daemon_threads = True
    print(f"[vLLM] 服务已就绪: http://{args.host}:{args.port} (健康检查 /health)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[vLLM] 收到中断信号，正在关闭服务...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
