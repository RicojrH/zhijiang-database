#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo " 枝江数据库 · WSL2 Ubuntu-ASR vLLM 环境一键安装脚本"
echo " 所有文件均位于 E:\\WSL\\Ubuntu-ASR 虚拟磁盘内，不占用 C 盘"
echo "================================================================"

echo ""
echo "==> [1/4] 检查 WSL2 NVIDIA GPU 直通状态..."
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[ERROR] WSL2 内未检测到 nvidia-smi！请先确认 Windows 已安装最新 NVIDIA 驱动并重启过 WSL。"
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo ""
echo "==> [2/4] 安装 Python 3.12 与音频基础系统依赖（sox / libsndfile1）..."
export DEBIAN_FRONTEND=noninteractive
# 国内网络优先切换清华 Ubuntu HTTP 镜像（最小化 ubuntu-base 尚未预装 ca-certificates，先走 http）
if [ -f /etc/apt/sources.list.d/ubuntu.sources ] && ! grep -q "tuna.tsinghua.edu.cn" /etc/apt/sources.list.d/ubuntu.sources; then
    sed -i 's|http://archive.ubuntu.com/ubuntu|http://mirrors.tuna.tsinghua.edu.cn/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://mirrors.tuna.tsinghua.edu.cn/ubuntu|g' /etc/apt/sources.list.d/ubuntu.sources || true
fi
apt-get update -qq
apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    sox libsndfile1 git curl ca-certificates build-essential

echo ""
echo "==> [3/4] 创建独立虚拟环境 /opt/qwen3-vllm-venv 并安装 qwen-asr[vllm]..."
VENV_DIR="/opt/qwen3-vllm-venv"
if [ ! -d "$VENV_DIR" ]; then
    python3.12 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
"$VENV_DIR/bin/pip" config set global.extra-index-url https://download.pytorch.org/whl/cu128
"$VENV_DIR/bin/pip" install -U pip setuptools wheel
# 先显式确保安装支持 RTX 50 系 (Blackwell sm_120) 的 CUDA 12.8/12.9 栈与 vLLM 0.14.0
"$VENV_DIR/bin/pip" install -U "qwen-asr[vllm]==0.0.6"
# 清理 pip 与 apt 缓存，保持虚拟磁盘轻量
rm -rf /root/.cache/pip /var/lib/apt/lists/*

echo ""
echo "==> [4/4] 验证 PyTorch CUDA / Blackwell sm_120 / vLLM / qwen-asr..."
"$VENV_DIR/bin/python" -c "
import torch, vllm, qwen_asr
print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA 不可用'
print('GPU:', torch.cuda.get_device_name(0), '| CC:', torch.cuda.get_device_capability(0))
print('vLLM:', vllm.__version__)
print('qwen-asr ready!')
"

echo ""
echo "[OK] WSL2 vLLM 推理环境安装完成！"
