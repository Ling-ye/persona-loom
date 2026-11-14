param([string]$Distribution = 'Ubuntu-24.04', [switch]$Install, [int]$Port = 7860)
$ErrorActionPreference = 'Stop'
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw '请先安装 WSL2 与 Ubuntu（管理员终端运行 wsl --install），并安装 NVIDIA Windows 驱动。'
}
$projectPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).ProviderPath
if ($projectPath -match '^\\\\wsl(?:\$|\.localhost)\\([^\\]+)\\(.*)$') {
    $Distribution = $Matches[1]
    $linuxProjectPath = '/' + $Matches[2].Replace('\', '/')
} else {
    $linuxProjectPath = (& wsl.exe -d $Distribution -- wslpath -a $projectPath).Trim()
    if ($LASTEXITCODE -ne 0) { throw '无法转换项目路径，请检查 WSL 发行版。' }
}
if ($Install) {
    & wsl.exe -d $Distribution -- bash "$linuxProjectPath/scripts/install.sh" --training
    if ($LASTEXITCODE -ne 0) { throw '安装未完成，请检查上方输出。' }
}
Write-Host "本地面板：http://127.0.0.1:$Port"
& wsl.exe -d $Distribution -- bash "$linuxProjectPath/scripts/start.sh" --port $Port
exit $LASTEXITCODE
