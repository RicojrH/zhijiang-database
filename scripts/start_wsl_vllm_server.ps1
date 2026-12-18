param(
    [string]$DistroName = "Ubuntu-ASR",
    [string]$Model = "Qwen/Qwen3-ASR-1.7B",
    [string]$Aligner = "Qwen/Qwen3-ForcedAligner-0.6B",
    [int]$Port = 18923,
    [double]$GpuMemoryUtilization = 0.58,
    [int]$MaxBatchSize = 192,
    [int]$MaxModelLen = 2048,
    [switch]$EnforceEager
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
$Drive = $Root.Substring(0, 1).ToLower()
$RelPath = ($Root.Substring(2) -replace "\\", "/")
$WslRoot = "/mnt/$Drive$RelPath"
$WslHfHome = "$WslRoot/data/cache/huggingface"
$WslServer = "$WslRoot/scripts/wsl_qwen3_vllm_server.py"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " 枝江数据库 · WSL2 vLLM Qwen3-ASR 极速推理服务（显存接力满血版）" -ForegroundColor Cyan
Write-Host " 模型: $Model + $Aligner（12GB 卡自动开启 sleep_relay 显存接力，零换页）" -ForegroundColor Gray
Write-Host " 地址: http://127.0.0.1:$Port | gpu_mem_util=$GpuMemoryUtilization | max_batch=$MaxBatchSize" -ForegroundColor Gray
Write-Host " 提示: 启动后保持本窗口开启，Windows 侧所有融合/重录脚本零显存自动提速" -ForegroundColor Yellow
Write-Host "==================================================================`n" -ForegroundColor Cyan

$ExtraFlags = ""
if ($EnforceEager) { $ExtraFlags += " --enforce-eager" }

# 注意：WSL2 下切勿设置 expandable_segments:True（与 WDDM CUDA VMM 冲突）；启动前自动清理异常中断残留的 0 字节编译缓存
$Cmd = "export PATH='/opt/qwen3-vllm-venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib' " +
       "HF_HOME='$WslHfHome' TMPDIR='/tmp/zj_vllm'; " +
       "mkdir -p /tmp/zj_vllm; " +
       "rm -rf /tmp/zj_vllm/torchinductor_*; " +
       "find /root/.cache/vllm/torch_compile_cache /tmp/torchinductor_root -type f -size 0 -delete 2>/dev/null || true; " +
       "/opt/qwen3-vllm-venv/bin/python -u '$WslServer' " +
       "--model '$Model' --aligner '$Aligner' " +
       "--host 127.0.0.1 --port $Port " +
       "--hf-home '$WslHfHome' " +
       "--gpu-memory-utilization $GpuMemoryUtilization " +
       "--max-batch-size $MaxBatchSize " +
       "--max-model-len $MaxModelLen$ExtraFlags"

& wsl.exe -d $DistroName -u root -- bash -lc $Cmd
exit $LASTEXITCODE
