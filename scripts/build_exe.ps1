# Build ClipForge.exe (the double-click desktop launcher) into the clipforge/ root.
#
# The exe is ONLY the tiny launcher (launcher/clipforge_launcher.py) - it spawns
# the installed Python against app.py, so the exe never needs rebuilding when the
# app code changes. Rebuild only if the launcher itself or the icon changes.
#
# NOTE: keep this file pure ASCII - PowerShell 5.1 reads BOM-less files as ANSI
# and UTF-8 punctuation turns into stray quote characters that break parsing.
#
# Usage (from clipforge/):  powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path "assets\clipforge.ico")) {
    python scripts\make_icon.py
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

python -m PyInstaller `
    --noconfirm --onefile --noconsole `
    --name ClipForge `
    --icon "$root\assets\clipforge.ico" `
    --distpath . `
    --workpath "build\pyinstaller" `
    --specpath "build" `
    "launcher\clipforge_launcher.py"

if ($LASTEXITCODE -eq 0 -and (Test-Path "ClipForge.exe")) {
    Write-Host ""
    Write-Host "Built $root\ClipForge.exe - double-click it to start ClipForge."
} else {
    Write-Host ""
    Write-Host "Build failed."
    exit 1
}
