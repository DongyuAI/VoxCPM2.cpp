# 下载 VoxCPM1.5 Q8_0 模型（Windows，仅用系统自带能力 + curl）
#
# clone 仓库后第一件事：运行本脚本把模型下到 models\quantized\ 下。
# 默认走 hf-mirror 镜像；支持断点续传（curl -C -）。缓存不写 C 盘。
#
# 用法：
#   .\download_model.ps1
#   .\download_model.ps1 -Url "https://huggingface.co/..."   # 换源

param(
    [string]$Url = "https://hf-mirror.com/bluryar/VoxCPM-GGUF/resolve/main/voxcpm1.5-q8_0-audiovae-f16.gguf",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot  = Split-Path -Parent $scriptDir
$modelDir  = Join-Path $repoRoot "models\quantized"
$outFile   = Join-Path $modelDir "voxcpm1.5-q8_0-audiovae-f16.gguf"
$expected  = 1031444192  # 字节，用于校验完整性

New-Item -ItemType Directory -Force -Path $modelDir | Out-Null

# 缓存环境变量（不写 C 盘）
$cacheRoot = "F:\Tsinglin_Voice\.cache\audiocpp-temp"
if (-not (Test-Path "F:\")) {
    $cacheRoot = Join-Path $scriptDir ".cache\audiocpp-temp"
}
New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
$env:TEMP = $cacheRoot
$env:TMP  = $cacheRoot

if ((Test-Path $outFile) -and -not $Force) {
    $cur = (Get-Item $outFile).Length
    if ($cur -eq $expected) {
        Write-Host "模型已存在且大小正确（$cur 字节），跳过下载。用 -Force 强制重下。" -ForegroundColor Green
        exit 0
    }
    Write-Host "模型存在但不完整（$cur / $expected 字节），断点续传..." -ForegroundColor Yellow
}

Write-Host "=== 下载 VoxCPM1.5 Q8_0 ===" -ForegroundColor Cyan
Write-Host "URL : $Url"
Write-Host "输出到: $outFile"
Write-Host "大小 : $expected 字节（983.7 MiB）"

# curl 断点续传（-C -），失败重试 3 次
$curl = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curl) {
    Write-Error "系统找不到 curl.exe（Windows 10 1803+ 自带）。请安装后重试。"
    exit 2
}

$ok = $false
for ($i = 1; $i -le 3; $i++) {
    Write-Host "第 $i 次尝试..."
    & curl.exe -L --retry 3 --retry-delay 2 -C - -o $outFile $Url
    if ($LASTEXITCODE -eq 0) { $ok = $true; break }
    Write-Host "curl 退出码 $LASTEXITCODE，重试..." -ForegroundColor Yellow
}

if (-not $ok) {
    Write-Error "下载失败 3 次。检查网络，或换 -Url 镜像源。"
    exit 4
}

# 校验
$finalSize = (Get-Item $outFile).Length
if ($finalSize -ne $expected) {
    Write-Error "大小不符：实际 $finalSize，期望 $expected。文件可能不完整，请删除后用 -Force 重下。"
    exit 5
}
# GGUF 魔数校验（前 4 字节应为 GGUF）
$fs = [System.IO.File]::OpenRead($outFile)
$buf = New-Object byte[] 4
$fs.Read($buf, 0, 4) | Out-Null
$fs.Close()
$magic = [System.Text.Encoding]::ASCII.GetString($buf)
if ($magic -ne "GGUF") {
    Write-Error "文件头不是 GGUF（读到 '$magic'）。下载内容有误。"
    exit 6
}

Write-Host "下载完成且校验通过：$outFile（$finalSize 字节，魔数 $magic）" -ForegroundColor Green
