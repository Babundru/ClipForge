# Build whisper.cpp with the Vulkan backend and fetch the medium.en model.
# Usage:  ./scripts/install_whisper_cpp.ps1
# Requires: git, cmake, a C++ toolchain (Visual Studio Build Tools), and the
#           LunarG Vulkan SDK on PATH.
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root      = Split-Path -Parent $ScriptDir
$Repo      = Join-Path $Root "whisper.cpp"
$Models    = Join-Path $Root "models"
$Model     = "ggml-medium.en.bin"
$ModelUrl  = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$Model"
$RepoUrl   = "https://github.com/ggml-org/whisper.cpp"

function Need($name) {
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) {
        throw "'$name' is required but was not found on PATH."
    }
}
Need git
Need cmake

Write-Host "==> whisper.cpp -> $Repo"
if (-not (Test-Path (Join-Path $Repo ".git"))) {
    git clone --depth 1 $RepoUrl $Repo
} else {
    Write-Host "    already cloned; pulling latest"
    Push-Location $Repo; git pull --ff-only; Pop-Location
}

# Build into a SHORT path under the user profile. whisper.cpp's Vulkan shader
# generator nests very deep build paths; under a long project path (e.g.
# Desktop\...\clipforge\whisper.cpp\build) MSBuild blows past the 260-char
# MAX_PATH limit and fails. ~/wcb keeps it well under the limit.
$Build = Join-Path $env:USERPROFILE "wcb"
Write-Host "==> Configuring (Vulkan backend) -> $Build"
cmake -S $Repo -B $Build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release

Write-Host "==> Building (Release)"
cmake --build $Build --config Release

Write-Host "==> Fetching model -> $Models\$Model"
New-Item -ItemType Directory -Force -Path $Models | Out-Null
$ModelPath = Join-Path $Models $Model
if (Test-Path $ModelPath) {
    Write-Host "    model already present, skipping download"
} else {
    Invoke-WebRequest -Uri $ModelUrl -OutFile $ModelPath
}

# MSVC nests binaries under bin\Release\
$bin = $null
foreach ($c in @(
    (Join-Path $Build "bin\Release\whisper-cli.exe"),
    (Join-Path $Build "bin\whisper-cli.exe"),
    (Join-Path $Build "bin\Release\main.exe"),
    (Join-Path $Build "bin\main.exe")
)) { if (Test-Path $c) { $bin = $c; break } }

Write-Host ""
Write-Host "Done."
if ($bin) {
    Write-Host "Binary: $bin"
    Write-Host "Add to .env (optional; auto-detected otherwise):"
    Write-Host "  WHISPER_CPP_BIN=$bin"
} else {
    Write-Warning "Could not locate the built binary under $Repo\build\bin\"
}
Write-Host "  WHISPER_MODEL_PATH=$ModelPath"
