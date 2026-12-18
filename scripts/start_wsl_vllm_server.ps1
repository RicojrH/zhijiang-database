param(
    [string]$DistroName = "Ubuntu-ASR",
    [string]$Model = "Qwen/Qwen3-ASR-1.7B",
    [string]$Aligner = "Qwen/Qwen3-ForcedAligner-0.6B",
    [int]$Port = 18923,
    [double]$GpuMemoryUtilization = 0.44,
    [int]$MaxBatchSize = 128,
    [int]$MaxModelLen = 2048,
    [switch]$SleepRelay,
    [switch]$EnforceEager,
    [switch]$NoAutoRestart
)

# 重要：WSL2 在本机带 localhost 代理时会向 stderr 输出中文提示，
# Windows PowerShell 5.1 若全局设置 ErrorActionPreference="Stop" 并对 wsl.exe 重定向 stderr (如 2>$null)，
# 会把普通提示误判为终止异常直接杀掉守护脚本！因此守护循环内严格使用 Continue 并显式检查 $LASTEXITCODE。
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
$Drive = $Root.Substring(0, 1).ToLower()
$RelPath = ($Root.Substring(2) -replace "\\", "/")
$WslRoot = "/mnt/$Drive$RelPath"
$WslHfHome = "$WslRoot/data/cache/huggingface"
$WslServer = "$WslRoot/scripts/wsl_qwen3_vllm_server.py"
$WslLogFile = "$WslRoot/data/tmp_asr/vllm_server.log"

$TmpDir = Join-Path $Root "data\tmp_asr"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
$WatchdogLog = Join-Path $TmpDir "vllm_watchdog.log"

function Write-WatchdogLog {
    param([string]$Message, [string]$Color = "Gray")
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $Message"
    Write-Host $line -ForegroundColor $Color
    try {
        Add-Content -Path $WatchdogLog -Value $line -Encoding UTF8 -ErrorAction SilentlyContinue
    } catch {}
}

function Stop-OrphanWslVllm {
    param([string]$Distro)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $null = & wsl.exe -d $Distro -u root -- bash -c "pkill -TERM -f '[w]sl_qwen3_vllm_server.py' 2>/dev/null || true; pkill -TERM -f '[V]LLM::EngineCore' 2>/dev/null || true; sleep 1; pkill -KILL -f '[w]sl_qwen3_vllm_server.py' 2>/dev/null || true; pkill -KILL -f '[V]LLM::EngineCore' 2>/dev/null || true" 2>&1
    } catch {}
    $ErrorActionPreference = $prev
}

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " 枝江数据库 · WSL2 vLLM Qwen3-ASR 极速推理服务（单进程双常驻 + 守护自愈版）" -ForegroundColor Cyan
Write-Host " 模型: $Model + $Aligner（单进程零 Swap、~200x 吞吐、异常自动重启）" -ForegroundColor Gray
Write-Host " 地址: http://127.0.0.1:$Port | gpu_mem_util=$GpuMemoryUtilization | max_batch=$MaxBatchSize" -ForegroundColor Gray
Write-Host " 日志: data\tmp_asr\vllm_server.log" -ForegroundColor Gray
Write-Host " 提示: 启动后保持本窗口开启，Windows 侧所有融合/重录脚本自动走极速通道" -ForegroundColor Yellow
Write-Host "==================================================================`n" -ForegroundColor Cyan

$ExtraFlags = ""
if ($EnforceEager) { $ExtraFlags += " --enforce-eager" }
if ($SleepRelay) { $ExtraFlags += " --sleep-relay" }

# 注意：
#   1. VLLM_ENABLE_V1_MULTIPROCESSING=0：单进程内嵌 EngineCore，共享唯一 CUDA 上下文，
#      省 ~2GB WSL 内存与 ~2GB Windows WDDM 提交，零 Swap 稳跑长任务；
#   2. WSL2 下切勿设置 expandable_segments:True（与 WDDM CUDA VMM 冲突）；
#      使用 max_split_size_mb:128 + garbage_collection_threshold:0.75 防止 PyTorch 缓存池膨胀。
$Cmd = "export PATH='/opt/qwen3-vllm-venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib' " +
       "HF_HOME='$WslHfHome' TMPDIR='/tmp/zj_vllm' " +
       "VLLM_ENABLE_V1_MULTIPROCESSING='0' " +
       "OPENBLAS_NUM_THREADS='2' OMP_NUM_THREADS='4' " +
       "PYTORCH_ALLOC_CONF='max_split_size_mb:128,garbage_collection_threshold:0.75'; " +
       "mkdir -p /tmp/zj_vllm; " +
       "rm -rf /tmp/zj_vllm/torchinductor_* /tmp/zj_vllm/tvm-ffi-* /tmp/zj_vllm/tmp* 2>/dev/null || true; " +
       "find /tmp/zj_vllm -maxdepth 1 -type s -delete 2>/dev/null || true; " +
       "find /root/.cache/vllm/torch_compile_cache /tmp/torchinductor_root -type f -size 0 -delete 2>/dev/null || true; " +
       "/opt/qwen3-vllm-venv/bin/python -u '$WslServer' " +
       "--model '$Model' --aligner '$Aligner' " +
       "--host 127.0.0.1 --port $Port " +
       "--hf-home '$WslHfHome' " +
       "--gpu-memory-utilization $GpuMemoryUtilization " +
       "--max-batch-size $MaxBatchSize " +
       "--max-model-len $MaxModelLen " +
       "--log-file '$WslLogFile'$ExtraFlags"

$ConsecutiveQuickCrashes = 0
$Attempt = 0

# 启动前先清理可能残留的旧实例，防止端口被占用
Stop-OrphanWslVllm -Distro $DistroName

while ($true) {
    $Attempt++
    $StartAt = Get-Date
    Write-WatchdogLog "启动 WSL2 vLLM 推理服务 (第 $Attempt 次, distro=$DistroName, port=$Port)..." "Cyan"

    $rc = -1
    try {
        & wsl.exe -d $DistroName -u root -- bash -lc $Cmd
        $rc = $LASTEXITCODE
    } catch {
        Write-WatchdogLog "[WARN] 调用 wsl.exe 发生异常: $($_.Exception.Message)" "Yellow"
        $rc = 1
    }

    $RunSec = [math]::Round(((Get-Date) - $StartAt).TotalSeconds, 1)
    if ($NoAutoRestart -or $rc -eq 0) {
        Write-WatchdogLog "vLLM 推理服务正常退出 (exit=$rc, 运行 ${RunSec}s)。" "Green"
        exit $rc
    }

    if ($RunSec -ge 60) {
        $ConsecutiveQuickCrashes = 0
    } else {
        $ConsecutiveQuickCrashes++
    }
    $DelaySec = [math]::Min(30, [int](3 * [math]::Pow(2, [math]::Min(4, [math]::Max(0, $ConsecutiveQuickCrashes - 1)))))
    Write-WatchdogLog "[WARN] vLLM 推理服务异常退出 (exit=$rc, 运行 ${RunSec}s, 连续快崩=$ConsecutiveQuickCrashes)，${DelaySec} 秒后清理残余进程并自动重启自愈（按 Ctrl+C 彻底退出）..." "Yellow"

    Stop-OrphanWslVllm -Distro $DistroName
    Start-Sleep -Seconds $DelaySec
}
