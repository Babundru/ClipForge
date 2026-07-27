#!/usr/bin/env bash
# Build whisper.cpp with the Vulkan backend and fetch the medium.en model.
# Usage:  bash scripts/install_whisper_cpp.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="$ROOT_DIR/whisper.cpp"
MODELS_DIR="$ROOT_DIR/models"
MODEL="ggml-medium.en.bin"
MODEL_URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/${MODEL}"
REPO_URL="https://github.com/ggml-org/whisper.cpp"

need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: '$1' is required but not found."; exit 1; }; }
need git
need cmake

echo "==> whisper.cpp -> $REPO_DIR"
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone --depth 1 "$REPO_URL" "$REPO_DIR"
else
  echo "    already cloned; pulling latest"
  git -C "$REPO_DIR" pull --ff-only || true
fi

echo "==> Configuring (Vulkan backend)"
cmake -S "$REPO_DIR" -B "$REPO_DIR/build" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release

echo "==> Building"
cmake --build "$REPO_DIR/build" --config Release -j"$(nproc 2>/dev/null || echo 4)"

echo "==> Fetching model -> $MODELS_DIR/$MODEL"
mkdir -p "$MODELS_DIR"
if [ -f "$MODELS_DIR/$MODEL" ]; then
  echo "    model already present, skipping download"
else
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail -o "$MODELS_DIR/$MODEL" "$MODEL_URL"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$MODELS_DIR/$MODEL" "$MODEL_URL"
  else
    echo "ERROR: need curl or wget to download the model."; exit 1
  fi
fi

BIN=""
for c in "$REPO_DIR/build/bin/whisper-cli" "$REPO_DIR/build/bin/main"; do
  [ -x "$c" ] && BIN="$c" && break
done

echo
echo "Done."
if [ -n "$BIN" ]; then
  echo "Binary: $BIN"
  echo "Add to .env (optional; auto-detected otherwise):"
  echo "  WHISPER_CPP_BIN=$BIN"
else
  echo "WARNING: could not locate the built binary under $REPO_DIR/build/bin/"
fi
echo "  WHISPER_MODEL_PATH=$MODELS_DIR/$MODEL"
