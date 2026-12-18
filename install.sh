#!/usr/bin/env bash
set -euo pipefail

POLY_DIR="${POLY_DIR:-$HOME/PolyStrata}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
BUILD_DIR="$POLY_DIR/terminal/build-poly-mmq"
CUDA_ARCH="${CUDA_ARCH:-75}"
JOBS="${JOBS:-$(nproc)}"

VERSION_FILE="$POLY_DIR/engine/third_party/ggml/VERSION.txt"
if [[ ! -f "$VERSION_FILE" ]]; then
  echo "[error] PolyStrata not found at $POLY_DIR (missing $VERSION_FILE)"
  exit 1
fi

for cmd in git cmake ninja g++ nvcc python3; do
  command -v "$cmd" >/dev/null 2>&1 || {
    echo "[error] Missing required tool: $cmd"
    echo "Install with: sudo apt install -y git cmake ninja-build build-essential python3 nvidia-cuda-toolkit"
    exit 1
  }
done

COMMIT=$(awk '{print $1}' "$VERSION_FILE")
echo "[1/4] Fetching pinned llama.cpp commit: $COMMIT"
mkdir -p "$LLAMA_DIR"
cd "$LLAMA_DIR"
git init -q
git remote remove origin 2>/dev/null || true
git remote add origin https://github.com/ggml-org/llama.cpp.git
git fetch --depth 1 origin "$COMMIT"
git checkout -q FETCH_HEAD

echo "[2/4] Patching common.cuh to force native dp4a on sm_75 (non-RTX GTX 16xx)"
python3 - "$LLAMA_DIR/ggml/src/ggml-cuda/common.cuh" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
old1 = "#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING\n#define TURING_MMA_AVAILABLE"
new1 = "#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE\n#define TURING_MMA_AVAILABLE"
old2 = "return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING;"
new2 = "return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;"
if old1 in s:
    s = s.replace(old1, new1, 1)
if old2 in s:
    s = s.replace(old2, new2, 1)
assert new1 in s and new2 in s, "Could not verify dp4a patch in common.cuh"
p.write_text(s)
print("  [ok] common.cuh patched for dp4a")
PY

echo "[3/4] Configuring & building strata-poly (MMQ=ON, sm_${CUDA_ARCH}, jobs=${JOBS})"
cmake -S "$POLY_DIR/engine" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_POLY_MMQ=ON \
  -DSTRATA_GGML_DIR="$LLAMA_DIR"

cmake --build "$BUILD_DIR" --target strata-poly -j"$JOBS"

echo "[4/4] Backing up original binary and installing dp4a MMQ strata-poly"
pkill -f "serve/server.py" || true
pkill -f "strata-poly" || true
sleep 1

TARGET_BIN="$POLY_DIR/terminal/engine-poly/strata-poly"
if [[ -f "$TARGET_BIN" && ! -f "${TARGET_BIN}.orig" ]]; then
  cp "$TARGET_BIN" "${TARGET_BIN}.orig"
  echo "  [ok] Backed up original -> ${TARGET_BIN}.orig"
fi

cp "$BUILD_DIR/strata-poly" "$TARGET_BIN"
chmod +x "$TARGET_BIN"
echo "[done] Installed dp4a MMQ strata-poly -> $TARGET_BIN"
