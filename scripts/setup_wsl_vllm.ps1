param(
    [string]$DistroName = "Ubuntu-ASR",
    [string]$InstallDir = "E:\WSL\Ubuntu-ASR",
    [string]$RootfsUrl = "https://mirrors.tuna.tsinghua.edu.cn/ubuntu-cdimage/ubuntu-base/releases/24.04/release/ubuntu-base-24.04.5-base-amd64.tar.gz",
    [string]$FallbackUrl = "https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/ubuntu-base-24.04.5-base-amd64.tar.gz",
    [switch]$SkipEnvInstall
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $PSScriptRoot

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " 枝江数据库 · WSL2 + vLLM 零 C 盘占用一键部署脚本" -ForegroundColor Cyan
Write-Host " 发行版名称: $DistroName | 安装位置: $InstallDir" -ForegroundColor Gray
Write-Host "==================================================================`n" -ForegroundColor Cyan

# 1. 检测 WSL2 运行时是否已启用（PowerShell 5.1 下 wsl.exe 含代理提示写 stderr，调用前切 Continue 避免误抛终止异常）
$wslOk = $false
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $null = & wsl.exe --version 2>&1
    if ($LASTEXITCODE -eq 0) { $wslOk = $true }
} catch {
    $wslOk = $false
}
$ErrorActionPreference = $prevEap

if (-not $wslOk) {
    Write-Host "[需要管理员权限] 尚未启用 WSL2 运行时！" -ForegroundColor Yellow
    Write-Host "请右键「以管理员身份运行」PowerShell，执行以下单行命令（不会在 C 盘装 Ubuntu）：" -ForegroundColor White
    Write-Host ""
    Write-Host "    wsl --install --no-distribution" -ForegroundColor Green
    Write-Host ""
    Write-Host "执行完成后，如果提示重启电脑请先重启，再重新运行本脚本即可自动把 Ubuntu-ASR 装到 E 盘。" -ForegroundColor Yellow
    exit 2
}

# 2. 检测发行版是否已导入到 E 盘
$existing = @()
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $rawList = & wsl.exe -l -q 2>&1
    if ($LASTEXITCODE -eq 0 -and $rawList) {
        $existing = $rawList | ForEach-Object { ("$_" -replace "`0", "").Trim() } | Where-Object { $_ -ne "" }
    }
} catch {}
$ErrorActionPreference = $prevEap

if ($existing -notcontains $DistroName) {
    $ParentDir = Split-Path -Parent $InstallDir
    New-Item -ItemType Directory -Force -Path $ParentDir, $InstallDir | Out-Null
    $TarPath = Join-Path $ParentDir "ubuntu-24.04-wsl-rootfs.tar.gz"

    if (-not (Test-Path $TarPath) -or (Get-Item $TarPath).Length -lt 20MB) {
        Write-Host "==> 正在下载 Ubuntu 24.04.5 Base RootFS 到 E 盘 ($TarPath, ~29MB)..." -ForegroundColor Cyan
        $downloaded = $false
        foreach ($url in @($RootfsUrl, $FallbackUrl)) {
            try {
                Write-Host "    尝试源: $url" -ForegroundColor Gray
                & curl.exe -fL --retry 3 --connect-timeout 20 -o $TarPath $url
                if ($LASTEXITCODE -eq 0 -and (Test-Path $TarPath) -and (Get-Item $TarPath).Length -gt 20MB) {
                    $downloaded = $true
                    break
                }
            } catch {}
        }
        if (-not $downloaded) {
            throw "下载 Ubuntu 24.04 WSL RootFS 失败，请检查网络或手动下载到 $TarPath 后重试。"
        }
    }

    Write-Host "==> 正在将 $DistroName 导入到 $InstallDir (WSL2, 零 C 盘占用)..." -ForegroundColor Cyan
    & wsl.exe --import $DistroName $InstallDir $TarPath --version 2
    if ($LASTEXITCODE -ne 0) {
        throw "wsl --import 失败（退出码 $LASTEXITCODE）。若提示缺少 WSL2 内核，请先在管理员终端运行: wsl --update"
    }
    Remove-Item -Force -ErrorAction SilentlyContinue $TarPath
    Write-Host "[OK] $DistroName 已成功导入到 $InstallDir！" -ForegroundColor Green
} else {
    Write-Host "[OK] 已检测到 WSL2 发行版 $DistroName，跳过导入。" -ForegroundColor Green
}

# 3. 构造 WSL 内项目路径并执行环境安装脚本
if (-not $SkipEnvInstall) {
    $Drive = $Root.Substring(0, 1).ToLower()
    $RelPath = ($Root.Substring(2) -replace "\\", "/")
    $WslRoot = "/mnt/$Drive$RelPath"
    $WslInstaller = "$WslRoot/scripts/wsl_install_env.sh"

    Write-Host "`n==> 正在 $DistroName 内安装 Python 3.12 + qwen-asr[vllm]..." -ForegroundColor Cyan
    & wsl.exe -d $DistroName -u root -- bash -lc "sed -i 's/\r$//' '$WslInstaller' && bash '$WslInstaller'"
    if ($LASTEXITCODE -ne 0) {
        throw "WSL2 内部环境安装失败（退出码 $LASTEXITCODE）。"
    }
}

Write-Host "`n==================================================================" -ForegroundColor Green
Write-Host " [ALL DONE] WSL2 vLLM 推理环境部署完成！" -ForegroundColor Green
Write-Host " 下一步：" -ForegroundColor White
Write-Host "   1. 若当前正在跑旧的 Windows ASR 窗口，请先 Ctrl+C 停止（已入库场次会自动断点续跑）" -ForegroundColor Gray
Write-Host "   2. 双击 启动WSL2_vLLM推理服务.bat，等待显示「服务已就绪」" -ForegroundColor Gray
Write-Host "   3. 照常双击 融合Qwen3与官方字幕.bat 或 使用Qwen3重录ASR字幕.bat，将自动走 vLLM 极速通道！" -ForegroundColor Gray
Write-Host "==================================================================" -ForegroundColor Green
