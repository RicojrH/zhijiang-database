param(
    [string]$Bvid = "",
    [int]$Days = 7,
    [string]$DateFrom = "",
    [string]$DateTo = "",
    [string]$Up = "",
    [int]$Limit = 0,
    [int]$Prefetch = 1,
    [switch]$Force,
    [switch]$SkipVoiceprint
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# 锁定所有缓存与临时目录在 E 盘项目内，绝不占用 C 盘
$env:HF_HOME = Join-Path $Root "data\cache\huggingface"
$env:MODELSCOPE_CACHE = Join-Path $Root "data\cache\modelscope"
$env:TMP = Join-Path $Root "data\tmp_asr"
$env:TEMP = $env:TMP
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128,garbage_collection_threshold:0.8"
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:MODELSCOPE_CACHE, $env:TMP | Out-Null

$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "未找到虚拟环境 Python: $Py"
}

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " 枝江数据库 · Qwen3-ASR v2 + B站官方字幕 自动互补融合工具" -ForegroundColor Cyan
Write-Host " 规则：Qwen3口语主轨 + 官方补漏段 + 官方中文演唱 - 过滤BGM乱码" -ForegroundColor Gray
Write-Host "==================================================================`n" -ForegroundColor Cyan

$ArgsList = @(
    "run.py", "backfill-asr",
    "--engine", "qwen3",
    "--retranscribe", "official_fuse",
    "--limit", "$Limit",
    "--workers", "1",
    "--prefetch", "$Prefetch"
)

if ($Bvid) {
    $ArgsList += @("--bvid", $Bvid)
} else {
    if ($DateFrom) {
        $ArgsList += @("--date-from", $DateFrom)
    } elseif ($Days -gt 0) {
        $ArgsList += @("--days", "$Days")
    }
    if ($DateTo) { $ArgsList += @("--date-to", $DateTo) }
    if ($Up) { $ArgsList += @("--up", $Up) }
}
if ($Force) { $ArgsList += "--force" }

& $Py @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "Qwen3 + 官方字幕融合过程返回非零退出码: $LASTEXITCODE"
}

if (-not $SkipVoiceprint) {
    Write-Host "`n==> 正在为融合后的新分 P 自动补跑声纹发言人标注..." -ForegroundColor Cyan
    if ($Bvid) {
        & $Py run.py run-voiceprint --bvid $Bvid --device auto
    } else {
        & $Py run.py run-voiceprint --scope all --limit 0 --device auto
    }
}

Write-Host "`n[OK] 融合完成！如需推送到公网，运行 一键更新并同步上云.bat -SyncOnly 即可。" -ForegroundColor Green
