param(
    [Parameter(Mandatory = $true)]
    [string]$RuntimeRoot
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$runtimeRoot = [System.IO.Path]::GetFullPath($RuntimeRoot)
if ($runtimeRoot.StartsWith($repoRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'RuntimeRoot must be outside the Git worktree.'
}

$uvCommand = Get-Command uv.exe -ErrorAction Stop
$uv = $uvCommand.Source
$cache = Join-Path $runtimeRoot 'uv-cache'
$temp = Join-Path $runtimeRoot 'tmp'
$pythonInstall = Join-Path $runtimeRoot 'uv-python'
$python = Join-Path $pythonInstall 'cpython-3.12.12-windows-x86_64-none\python.exe'
$venv = Join-Path $runtimeRoot 'qwen-win-local-eval-venv'

New-Item -ItemType Directory -Force -Path $runtimeRoot, $cache, $temp | Out-Null
$env:UV_CACHE_DIR = $cache
$env:TEMP = $temp
$env:TMP = $temp
Push-Location $PSScriptRoot
try {

if (-not (Test-Path -LiteralPath $python)) {
    & $uv python install 3.12.12 --install-dir $pythonInstall --no-bin --no-registry
    if ($LASTEXITCODE -ne 0) { throw 'uv Python installation failed.' }
}
if (-not (Test-Path -LiteralPath $venv)) {
    & $uv venv --python $python --seed $venv
    if ($LASTEXITCODE -ne 0) { throw 'uv virtual environment creation failed.' }
}

$venvPython = Join-Path $venv 'Scripts\python.exe'
& $uv pip sync --python $venvPython --require-hashes (Join-Path $PSScriptRoot 'requirements-cpu-windows.lock')
if ($LASTEXITCODE -ne 0) { throw 'Hash-checked dependency sync failed.' }
& $uv pip install --python $venvPython 'pip==25.3'
if ($LASTEXITCODE -ne 0) { throw 'Pinned pip bootstrap failed.' }
& $venvPython -m src.preflight --backend cpu-windows
if ($LASTEXITCODE -ne 0) { throw 'Windows CPU preflight failed.' }
}
finally {
    Pop-Location
}
