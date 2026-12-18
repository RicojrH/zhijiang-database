"""顶层快捷启动脚本: python run.py <command> ..."""

from __future__ import annotations

import os
import sys

# 限制 OpenBLAS/MKL 默认线程池（多核 Windows 下默认会为每进程预提交 ~750MB 虚拟内存），
# 防止 Web 后端与 ASR/声纹进程叠加撑爆 Windows 虚拟提交上限（WDDM 共享提交）。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")

from zhijiang_corpus.cli import main

if __name__ == "__main__":
    sys.exit(main())
