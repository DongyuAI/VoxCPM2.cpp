# VoxCPM1.5 常驻服务一键启动脚本（Windows）
#
# 作用：启动 voxcpm-server.exe，把 VoxCPM1.5 Q8_0 模型一次性加载进显存并常驻，
#       之后通过 HTTP 对外提供服务（见 README.md / voxcpm_client.py）。
#
# 设计：
#   - 全部路径相对本脚本所在目录，clone 到任意电脑都能用。
#   - 缓存临时文件只写 F 盘（若本机无 F 盘则退回脚本目录下 .cache，绝不写 C 盘 TEMP）。
#   - 关键参数 --inference-timesteps 6（质量底线）、--max-decode-steps 688（解除 128 帧截断）。
#
# 用法：
#   .\start_server.ps1                       # 默认前台常驻，Ctrl+C 停止
#   .\start_server.ps1 -Backend cuda          # 指定 CUDA（默认 auto）
#   .\start_server.ps1 -Port 8080 -ApiKey xxx # 指定端口和鉴权令牌
#   .\start_server.ps1 -Backend cpu           # 无显卡的电脑用 CPU

param(
    [string]$Backend = "auto",          # auto | cuda | cpu | vulkan
    [int]$Port = 8080,
    [string]$HostAddr = "127.0.0.1",    # 远程访问用 0.0.0.0
    [string]$ModelName = "voxcpm-1.5",  # 客户端请求体里的 model 字段须与此一致
    [string]$ApiKey = "",               # 留空则 --disable-auth
    [int]$Threads = 8,
    [int]$InferenceTimesteps = 6,       # 6 步质量底线，禁止下调
    [int]$MaxDecodeSteps = 688,         # 覆盖 service_cap=128，避免 100 字被截断
    [string]$ExePath = "",              # 留空自动探测
    [string]$ModelPath = "",            # 留空用默认相对路径
    [switch]$SkipDownloadCheck          # 跳过模型存在性检查
)

$ErrorActionPreference = "Stop"

# ---- 路径：全部相对脚本自身 ----
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot  = Split-Path -Parent $scriptDir          # voice_service 的上一级 = VoxCPM.cpp 仓根

# ---- 缓存：绝不写 C 盘 ----
$cacheRoot = "F:\Tsinglin_Voice\.cache\audiocpp-temp"
if (-not (Test-Path "F:\")) {
    $cacheRoot = Join-Path $scriptDir ".cache\audiocpp-temp"
}
New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
$env:TEMP = $cacheRoot
$env:TMP  = $cacheRoot

# ---- 定位 exe ----
if ([string]::IsNullOrWhiteSpace($ExePath)) {
    $candidates = @(
        (Join-Path $repoRoot "build-cuda3\examples\voxcpm-server.exe"),
        (Join-Path $repoRoot "build-cudagraph\examples\voxcpm-server.exe"),
        (Join-Path $repoRoot "build-cuda\examples\voxcpm-server.exe"),
        (Join-Path $repoRoot "build\examples\voxcpm-server.exe")
    )
    $ExePath = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if ([string]::IsNullOrWhiteSpace($ExePath) -or -not (Test-Path $ExePath)) {
    Write-Error "找不到 voxcpm-server.exe。请先编译（见 README.md 的编译章节），或用 -ExePath 显式指定。"
    exit 2
}

# ---- 定位模型 ----
if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $ModelPath = Join-Path $repoRoot "models\quantized\voxcpm1.5-q8_0-audiovae-f16.gguf"
}
if (-not $SkipDownloadCheck -and -not (Test-Path $ModelPath)) {
    Write-Error "找不到模型：$ModelPath`n请先运行 .\download_model.ps1 下载，或用 -ModelPath 指定。"
    exit 3
}

# ---- 音色目录 ----
$voiceDir = Join-Path $scriptDir "voices"
New-Item -ItemType Directory -Force -Path $voiceDir | Out-Null

# ---- CUDA DLL 路径 ----
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
if (Test-Path $cudaBin) {
    $env:PATH = "$cudaBin;$env:PATH"
}

# ---- 组装参数 ----
$argsList = @(
    "--model-path", $ModelPath,
    "--model-name", $ModelName,
    "--voice-dir", $voiceDir,
    "--backend", $Backend,
    "--threads", "$Threads",
    "--host", $HostAddr,
    "--port", "$Port",
    "--inference-timesteps", "$InferenceTimesteps",
    "--max-decode-steps", "$MaxDecodeSteps"
)
if ([string]::IsNullOrWhiteSpace($ApiKey)) {
    $argsList += "--disable-auth"
} else {
    $argsList += @("--api-key", $ApiKey)
}

Write-Host "=== VoxCPM1.5 常驻服务 ===" -ForegroundColor Cyan
Write-Host "exe      : $ExePath"
Write-Host "model    : $ModelPath"
Write-Host "voiceDir : $voiceDir"
Write-Host "listen   : http://${HostAddr}:${Port}"
Write-Host "timsteps : $InferenceTimesteps (质量底线)"
Write-Host "maxSteps : $MaxDecodeSteps (解除 128 帧截断)"
Write-Host "auth     : $(if ([string]::IsNullOrWhiteSpace($ApiKey)) { 'disabled' } else { 'Bearer' })"
Write-Host "提示：healthz 返回 ok 即表示模型已加载完毕并常驻；Ctrl+C 停止。" -ForegroundColor Yellow
Write-Host ""

& $ExePath @argsList
exit $LASTEXITCODE
