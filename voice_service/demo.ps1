# 端到端演示：等服务就绪 -> 注册音色 -> 合成语音
# 前置：start_server.ps1 已在另一个终端运行（模型已常驻加载）
#
# 用法：
#   .\demo.ps1
#   .\demo.ps1 -VoiceId myvoice -Text "要合成的文本"

param(
    [string]$Url = "http://127.0.0.1:8080",
    [string]$Model = "voxcpm-1.5",
    [string]$ApiKey = "",
    [string]$VoiceId = "taiyi",
    [string]$PromptText = "对，这就是我，万人敬仰的太乙真人。",
    [string]$PromptAudio = "",
    [string]$Text = "大家好，欢迎收听今天的节目。人工智能技术正在快速发展，语音合成已经能够生成非常自然流畅的声音。",
    [string]$Out = ""
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot  = Split-Path -Parent $scriptDir
if ([string]::IsNullOrWhiteSpace($PromptAudio)) {
    $PromptAudio = Join-Path $repoRoot "examples\tai_yi_xian_ren.wav"
}
if ([string]::IsNullOrWhiteSpace($Out)) {
    $Out = Join-Path $scriptDir "demo_out.wav"
}

$py = "python"
$env:VOXCPM_API_KEY = $ApiKey
$client = Join-Path $scriptDir "voxcpm_client.py"
$common = @("--url", $Url, "--model", $Model)

Write-Host "=== 1. 等待服务就绪 ===" -ForegroundColor Cyan
& $py $client @common wait
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== 2. 注册音色 '$VoiceId'（若已存在会报 409，可换 id 或先 delete-voice）===" -ForegroundColor Cyan
& $py $client @common register --voice $VoiceId --text $PromptText --audio $PromptAudio
if ($LASTEXITCODE -ne 0) {
    Write-Host "注册失败（可能音色已存在）。继续尝试用现有音色合成..." -ForegroundColor Yellow
}

Write-Host "=== 3. 合成语音 ===" -ForegroundColor Cyan
& $py $client @common synthesize --text $Text --voice $VoiceId --out $Out --format wav
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "完成：$Out" -ForegroundColor Green
