<#
.SYNOPSIS
    启动个人知识库 Web 界面：.\run.ps1 [端口]
#>
param(
    [int]$Port = 5000,
    [string]$BindHost = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Venv = if ($env:KB_VENV) { $env:KB_VENV } else { Join-Path $HOME "venvs\kb-lab" }
$KbExe = Join-Path $Venv "Scripts\kb.exe"

if (-not (Test-Path $KbExe)) {
    $cmd = Get-Command kb -ErrorAction SilentlyContinue
    if ($cmd) {
        $KbExe = $cmd.Source
    } else {
        Write-Host "没找到虚拟环境 $Venv，也没有全局 kb 命令。先建一个：" -ForegroundColor Yellow
        Write-Host "  uv venv $Venv --python 3.12"
        Write-Host "  & `"$Venv\Scripts\python.exe`" -m pip install -e ."
        exit 1
    }
}

$DbPath = if ($env:KB_DB) { $env:KB_DB } else { "data\chroma" }
if (-not (Test-Path $DbPath)) {
    Write-Host "索引还不存在，先建：$KbExe build data\docs" -ForegroundColor Yellow
    exit 1
}

Write-Host "知识库：$((Resolve-Path $DbPath).Path)"
Write-Host "打开 http://${BindHost}:${Port}"
& $KbExe --db $DbPath serve --host $BindHost --port $Port
