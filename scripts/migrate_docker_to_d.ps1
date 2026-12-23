#Requires -Version 5.1
#Requires -RunAsAdministrator

[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$appRoot = 'D:\APP'
$installDir = Join-Path $appRoot 'DockerDesktop'
$dataDir = Join-Path $appRoot 'DockerDesktopData'
$installerDir = Join-Path $appRoot 'DockerDesktopInstaller'
$installerPath = Join-Path $installerDir 'Docker Desktop Installer.exe'
$logPath = Join-Path $installerDir 'migration.log'
$downloadUrl = 'https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe'

function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Assert-PathUnderRoot {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string[]]$AllowedRoots
    )

    $fullPath = [System.IO.Path]::GetFullPath($Path)
    foreach ($root in $AllowedRoots) {
        $fullRoot = [System.IO.Path]::GetFullPath($root).TrimEnd('\') + '\'
        if ($fullPath.StartsWith($fullRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            return $fullPath
        }
    }
    throw "拒绝处理不在允许目录中的路径：$fullPath"
}

function Remove-VerifiedDockerCache {
    param([Parameter(Mandatory)][string]$Path, [Parameter(Mandatory)][string[]]$AllowedRoots)

    $fullPath = Assert-PathUnderRoot -Path $Path -AllowedRoots $AllowedRoots
    $name = Split-Path -Leaf $fullPath
    if ($name -notmatch '(?i)^Docker Desktop Installer.*\.exe$|^Docker\.DockerDesktop(?:_|$)|^DockerDesktop(?:_|$)') {
        throw "拒绝删除名称不明确属于 Docker Desktop 的项目：$fullPath"
    }
    Remove-Item -LiteralPath $fullPath -Recurse -Force
    Write-Host "已删除 Docker 安装缓存：$fullPath"
}

if (-not (Test-Path -LiteralPath 'D:\')) {
    throw '没有检测到 D 盘，迁移已停止。'
}

$drive = Get-PSDrive -Name D
if ($drive.Free -lt 15GB) {
    throw ('D 盘可用空间不足 15 GB，当前可用约 {0:N1} GB。' -f ($drive.Free / 1GB))
}

New-Item -ItemType Directory -Path $installDir, $dataDir, $installerDir -Force | Out-Null
Start-Transcript -LiteralPath $logPath -Append | Out-Null

try {
    Write-Step '记录迁移前状态'
    Write-Host "目标程序目录：$installDir"
    Write-Host "目标容器数据目录：$dataDir"
    Write-Host ('D 盘可用空间：{0:N1} GB' -f ($drive.Free / 1GB))

    $oldInstallDir = 'C:\Program Files\Docker\Docker'
    if (Test-Path -LiteralPath $oldInstallDir) {
        Write-Host "检测到旧程序目录：$oldInstallDir"
    } else {
        Write-Host '未检测到默认的 C 盘 Docker Desktop 程序目录。'
    }

    $dockerDistributions = & wsl.exe --list --quiet 2>$null |
        ForEach-Object { $_.Trim([char]0).Trim() } |
        Where-Object { $_ -match '^docker-desktop(?:-data)?$' }
    if ($dockerDistributions) {
        Write-Warning ('检测到 Docker WSL 数据发行版：' + ($dockerDistributions -join ', '))
        Write-Warning '卸载器通常会保留 Docker 数据，但本脚本不会强制删除任何 WSL 发行版或用户容器数据。'
    }

    Write-Step '将 Docker 官方安装程序下载到 D 盘'
    Invoke-WebRequest -Uri $downloadUrl -OutFile $installerPath -UseBasicParsing

    $signature = Get-AuthenticodeSignature -LiteralPath $installerPath
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch '(?i)Docker') {
        throw "安装程序数字签名校验失败。状态：$($signature.Status)，签名者：$($signature.SignerCertificate.Subject)"
    }
    Write-Host "数字签名有效：$($signature.SignerCertificate.Subject)"

    Write-Step '卸载当前 Docker Desktop'
    $installed = Get-Package -Name 'Docker Desktop' -ErrorAction SilentlyContinue
    if ($installed -or (Test-Path -LiteralPath $oldInstallDir)) {
        $uninstallProcess = Start-Process -FilePath $installerPath -Wait -PassThru -ArgumentList 'uninstall'
        if ($uninstallProcess.ExitCode -notin 0, 3010) {
            throw "Docker Desktop 卸载失败，退出码：$($uninstallProcess.ExitCode)"
        }
    } else {
        Write-Host '没有发现需要卸载的 Docker Desktop，直接进行安装。'
    }

    Write-Step '将 Docker Desktop 和 WSL 容器数据安装到 D:\APP'
    $arguments = @(
        'install'
        '--accept-license'
        '--backend=wsl-2'
        "--installation-dir=$installDir"
        "--wsl-default-data-root=$dataDir"
        '--no-windows-containers'
    )
    $installProcess = Start-Process -FilePath $installerPath -Wait -PassThru -ArgumentList $arguments
    if ($installProcess.ExitCode -notin 0, 3010) {
        throw "Docker Desktop 安装失败，退出码：$($installProcess.ExitCode)。安装包仍保留在 $installerPath，可用于修复。"
    }

    $dockerDesktopExe = Join-Path $installDir 'Docker Desktop.exe'
    if (-not (Test-Path -LiteralPath $dockerDesktopExe)) {
        throw "安装程序已结束，但没有找到：$dockerDesktopExe"
    }

    Write-Step '清理 C 盘中明确属于 Docker Desktop 的安装下载缓存'
    $allowedCleanupRoots = @(
        $env:TEMP
        (Join-Path $env:LOCALAPPDATA 'Temp')
        (Join-Path $env:USERPROFILE 'Downloads')
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique

    $cacheCandidates = foreach ($root in $allowedCleanupRoots) {
        Get-ChildItem -LiteralPath $root -Force -ErrorAction SilentlyContinue |
            Where-Object {
                $_.Name -match '(?i)^Docker Desktop Installer.*\.exe$|^Docker\.DockerDesktop(?:_|$)|^DockerDesktop(?:_|$)'
            }
    }
    foreach ($candidate in ($cacheCandidates | Sort-Object FullName -Unique)) {
        Remove-VerifiedDockerCache -Path $candidate.FullName -AllowedRoots $allowedCleanupRoots
    }

    Write-Step '迁移完成'
    Write-Host "Docker Desktop：$installDir" -ForegroundColor Green
    Write-Host "Docker WSL 数据：$dataDir" -ForegroundColor Green
    Write-Host "D 盘安装程序：$installerPath" -ForegroundColor Green
    Write-Host '脚本没有删除 Docker WSL 发行版、镜像、容器或用户配置。'
    Write-Host '现在可以启动 Docker Desktop；首次启动可能需要等待几分钟。'
}
finally {
    Stop-Transcript | Out-Null
}
