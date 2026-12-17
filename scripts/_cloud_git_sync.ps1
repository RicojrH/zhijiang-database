function Sync-CloudGitRepo {
    <#
    .SYNOPSIS
    Syncs the cloud repository to main: tries remote git pull first,
    and falls back to pushing a local git bundle over SSH if GitHub is unreachable.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$CloudHost,
        [Parameter(Mandatory = $true)][string]$CloudAppDir,
        [Parameter(Mandatory = $true)][string]$RootDir
    )

    $PullScript = @"
set -e
cd $CloudAppDir
cp -f config/feedback.json /tmp/zj_feedback_bak.json 2>/dev/null || true
git checkout -- config/announcements.json 2>/dev/null || true
git checkout -- config/feedback.json 2>/dev/null || true
if timeout 15 git pull --ff-only -q origin main >/dev/null 2>&1; then
    PULL_OK=1
else
    PULL_OK=0
fi
if [ -f /tmp/zj_feedback_bak.json ]; then
    mv -f /tmp/zj_feedback_bak.json config/feedback.json
fi
if [ "`$PULL_OK" = "1" ]; then
    echo "PULL_OK"
else
    echo "PULL_FAIL"
fi
"@
    $PullScript = $PullScript -replace "`r`n", "`n"
    $PullResult = (& ssh $CloudHost $PullScript) -join "`n"
    if ($LASTEXITCODE -ne 0) {
        throw "SSH 连接服务器拉取代码失败，请检查网络连接或服务器密钥。"
    }

    if ($PullResult -match "PULL_OK") {
        return
    }

    Write-Host "    [提示] 服务器直连 GitHub 超时或失败，改用本地仓库通过 SSH 推送代码..." -ForegroundColor Yellow

    $LocalHead = (& git -C $RootDir rev-parse main 2>$null).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $LocalHead) {
        throw "无法获取本地 main 分支提交记录。"
    }

    $RemoteHead = (& ssh $CloudHost "git -C $CloudAppDir rev-parse HEAD 2>/dev/null").Trim()
    if ($RemoteHead -eq $LocalHead) {
        Write-Host "    [OK] 云端代码已与本地 main 一致，无需推送。" -ForegroundColor Green
        return
    }

    $TmpDir = Join-Path $RootDir "data\tmp_asr"
    New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
    $BundleFile = Join-Path $TmpDir "zhijiang_code.bundle"
    Remove-Item -Force -ErrorAction SilentlyContinue $BundleFile

    try {
        $UsedIncremental = $false
        if ($RemoteHead) {
            & git -C $RootDir merge-base --is-ancestor $RemoteHead main 2>$null
            if ($LASTEXITCODE -eq 0) {
                & git -C $RootDir bundle create $BundleFile "${RemoteHead}..main" 2>$null
                if ($LASTEXITCODE -eq 0) {
                    $UsedIncremental = $true
                }
            }
        }
        if (-not $UsedIncremental) {
            & git -C $RootDir bundle create $BundleFile main 2>$null
            if ($LASTEXITCODE -ne 0) {
                throw "本地生成 git bundle 失败。"
            }
        }

        & scp -q $BundleFile "${CloudHost}:/tmp/zhijiang_code.bundle"
        if ($LASTEXITCODE -ne 0) {
            throw "SCP 上传代码包失败。"
        }

        $ApplyBundleCmd = @"
set -e
cd $CloudAppDir
git pull --ff-only -q /tmp/zhijiang_code.bundle main
rm -f /tmp/zhijiang_code.bundle
"@
        $ApplyBundleCmd = $ApplyBundleCmd -replace "`r`n", "`n"
        & ssh $CloudHost $ApplyBundleCmd
        if ($LASTEXITCODE -ne 0) {
            throw "云端合并本地代码包失败（请确认云端无未提交或分叉改动）。"
        }
        Write-Host "    [OK] 已通过 SSH 兜底同步最新代码到云端。" -ForegroundColor Green
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $BundleFile
    }
}
