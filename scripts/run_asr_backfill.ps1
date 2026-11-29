param(
    [ValidateSet("qwen3", "whisper", "auto")]
    [string]$Engine = "qwen3",
    [string]$Model = "Qwen/Qwen3-ASR-1.7B",
    [ValidateSet("none", "legacy", "whisper", "asr_all", "all")]
    [string]$Retranscribe = "none",
    [int]$ShardIndex = 0,
    [int]$ShardTotal = 1,
    [int]$BatchSize = 0,
    [string]$Bvid = "",
    [string]$Up = "",
    [string]$DateFrom = "",
    [string]$DateTo = "",
    [switch]$IncludeAsrEmpty,
    [switch]$Force,
    [switch]$HfMirror
)

$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "Zhijiang GPU ASR ($Engine/$Retranscribe) [$($ShardIndex + 1)/$ShardTotal] - RTX 5070 Ti"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:HF_HOME = Join-Path $Root "data\cache\huggingface"
$env:MODELSCOPE_CACHE = Join-Path $Root "data\cache\modelscope"
$env:TMP = Join-Path $Root "data\tmp_asr"
$env:TEMP = $env:TMP
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:MODELSCOPE_CACHE, $env:TMP | Out-Null

$EffBatch = $BatchSize
if ($EffBatch -le 0) {
    $EffBatch = if ($Engine -eq "whisper") { 12 } else { 4 }
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  枝江直播回放 GPU ASR - 分片 [$($ShardIndex + 1)/$ShardTotal]" -ForegroundColor Cyan
Write-Host "  引擎=$Engine | 模型=$Model | 模式=$Retranscribe | batch=$EffBatch" -ForegroundColor Green
Write-Host "  缓存与临时音频全在 E 盘 data\ 目录 | Ctrl+C 安全暂停并支持断点续跑" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$PyArgs = @(
    "-u", "$Root\run.py", "backfill-asr",
    "--engine", $Engine,
    "--model", $Model,
    "--retranscribe", $Retranscribe,
    "--limit", "0",
    "--batch-size", "$EffBatch",
    "--workers", "1",
    "--prefetch", "1",
    "--shard-index", "$ShardIndex",
    "--shard-total", "$ShardTotal"
)
if ($Engine -eq "whisper") {
    $PyArgs += @("--compute-type", "int8_float16", "--beam-size", "2")
}
if ($Bvid) { $PyArgs += @("--bvid", $Bvid) }
if ($Up) { $PyArgs += @("--up", $Up) }
if ($DateFrom) { $PyArgs += @("--date-from", $DateFrom) }
if ($DateTo) { $PyArgs += @("--date-to", $DateTo) }
if ($IncludeAsrEmpty) { $PyArgs += "--include-asr-empty" }
if ($Force) { $PyArgs += "--force" }
if ($HfMirror) { $PyArgs += "--hf-mirror" }

& "$Root\.venv\Scripts\python.exe" @PyArgs

Write-Host ""
Write-Host "[完成] 分片 [$($ShardIndex + 1)/$ShardTotal] 已全部跑完！" -ForegroundColor Green
Read-Host "按回车键退出"
