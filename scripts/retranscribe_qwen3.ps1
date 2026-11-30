param(
    [ValidateSet("asr_all", "whisper", "legacy", "all")]
    [string]$Mode = "asr_all",
    [string]$Model = "Qwen/Qwen3-ASR-1.7B",
    [int]$Processes = 1,
    [int]$BatchSize = 4,
    [int]$Limit = 0,
    [string]$Bvid = "",
    [string]$Up = "",
    [string]$DateFrom = "",
    [string]$DateTo = "",
    [switch]$IncludeAsrEmpty,
    [switch]$Force,
    [switch]$HfMirror
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:HF_HOME = Join-Path $Root "data\cache\huggingface"
$env:MODELSCOPE_CACHE = Join-Path $Root "data\cache\modelscope"
$env:TMP = Join-Path $Root "data\tmp_asr"
$env:TEMP = $env:TMP
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128,garbage_collection_threshold:0.8"
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:MODELSCOPE_CACHE, $env:TMP | Out-Null

$Py = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host " 枝江数据库 · Qwen3-ASR 高精度重推理（支持断点续跑）" -ForegroundColor Cyan
Write-Host " 模型: $Model + ForcedAligner-0.6B | batch=$BatchSize | 进程数=$Processes" -ForegroundColor Gray
Write-Host " 模式: $Mode（asr_all=重录全部已ASR推理场次，不动B站官方字幕，自动跳过已升级分P）" -ForegroundColor Gray
Write-Host " 提示: 重录后会清零对应分P的 voiceprint_status，便于后续自动重跑声纹标注" -ForegroundColor Gray
Write-Host "========================================================`n" -ForegroundColor Cyan

$CommonArgs = @(
    "run.py", "backfill-asr",
    "--engine", "qwen3",
    "--model", $Model,
    "--retranscribe", $Mode,
    "--limit", "$Limit",
    "--batch-size", "$BatchSize",
    "--workers", "1",
    "--prefetch", "2"
)
if ($Bvid) { $CommonArgs += @("--bvid", $Bvid) }
if ($Up) { $CommonArgs += @("--up", $Up) }
if ($DateFrom) { $CommonArgs += @("--date-from", $DateFrom) }
if ($DateTo) { $CommonArgs += @("--date-to", $DateTo) }
if ($IncludeAsrEmpty) { $CommonArgs += "--include-asr-empty" }
if ($Force) { $CommonArgs += "--force" }
if ($HfMirror) { $CommonArgs += "--hf-mirror" }

if ($Processes -le 1) {
    & $Py -u @CommonArgs
} else {
    $jobs = @()
    for ($i = 0; $i -lt $Processes; $i++) {
        $argList = @("-u") + $CommonArgs + @("--shard-index", "$i", "--shard-total", "$Processes")
        Write-Host ("启动独立 GPU 进程分片 {0}/{1}..." -f ($i + 1), $Processes) -ForegroundColor Cyan
        $jobs += Start-Process -FilePath $Py -ArgumentList $argList -WorkingDirectory $Root -NoNewWindow -PassThru
    }
    foreach ($p in $jobs) {
        $p.WaitForExit()
    }
}

Write-Host "`n[OK] 本轮 Qwen3-ASR 高精度重推理结束！运行 一键更新并同步上云.bat -SyncOnly 即可增量同步到线上。" -ForegroundColor Green
