# polystrata-4gb-boost

**4× faster prefill (`49 → 198 t/s`), `~35 t/s` sustained thinking decode, `43–50 t/s` sustained coding decode, and full native `256K` (`262,144`) context on Qwen4-35B-A3B (`IQ3_S-GSQ`) — running on a 2019 4 GB NVIDIA GTX 1650 laptop (16 GB RAM).**

Built for **4 GB VRAM / non-RTX Turing & Pascal GPUs** (GTX 1650, GTX 1650 Ti, GTX 1660, GTX 1660 Super/Ti, GTX 1060/1070/1080) running [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata).

| Before (Stock `v0.1.66` — `49 t/s` prefill @ 100% GPU) | After (`dp4a` MMQ + 4 GB Preset — `178–198 t/s` prefill & `43.2 t/s` decode) |
|---|---|
| ![Before: 49 t/s stock prefill](assets/before-prefill.jpg) | ![After: 178 t/s dp4a MMQ prefill](assets/after-prefill.jpg) |

![Sustained 43.2 t/s decode over 4,208 tokens & 198 t/s prefill on GTX 1650](assets/after-decode.jpg)

![Full native 256K context on 4 GB GTX 1650 with 400 GPU experts & only 5.0/15 GB RAM](assets/after-256k.jpg)

---

## Why Stock PolyStrata Stalls on GTX 1650 / 1660

1. **The `sm_75` Turing without Tensor Cores Trap:**  
   GTX 1650 (TU117) and GTX 1660 (TU116) report CUDA compute capability `sm_75` — identical to RTX 2060/2080 — **but have zero Tensor Cores**.
   - Stock `strata-poly` (`STRATA_POLY_MMQ=OFF`) falls back to slow FP16/cuBLAS dequantization during prefill (**~49 t/s** at 100% GPU utilization).
   - Unpatched `ggml-cuda` (`STRATA_POLY_MMQ=ON`) enables `TURING_MMA_AVAILABLE` on `sm_75`, assuming RTX Tensor Core `IMMA` instructions exist.
2. **62K FP16 KV Cache Starves 4 GB VRAM:**  
   Default FP16 KV + `mmap` PLE n-gram tables squeeze GPU expert cache down to **125 experts (0.1 GB)**, trigger **2+ GB of swap thrashing** on 16 GB RAM laptops, and throw `no VRAM for a prompt's buffers` around **28K context**.

### What This Repo Does
- Shallow-fetches the exact `llama.cpp` commit pinned in `PolyStrata/engine/third_party/ggml/VERSION.txt`
- Patches `ggml/src/ggml-cuda/common.cuh` (2 lines) to disable Turing Tensor Core `IMMA` on `sm_75`, forcing pure native hardware **`__dp4a`** MMQ kernels
- Compiles `strata-poly` cleanly with `-DSTRATA_POLY_MMQ=ON -DCMAKE_CUDA_ARCHITECTURES=75`
- Applies a verified **4 GB VRAM / 16 GB RAM / 62K context** flag preset (`--kv q4_0 --kv-block-cache 1024 --kv-block-stage-above 0 --ple-direct --cold-lut --vram-pool`) that eliminates 28K+ OOMs and keeps PCIe + GPU saturated

---

## Verified Sustained Benchmarks

**Test Machine:** ASUS TUF Gaming FX505GT · NVIDIA GeForce GTX 1650 (4 GB VRAM, 50 W TDP) · Intel Core i5-9300H (4c/8t) · 16 GB DDR4 RAM · Ubuntu Linux · CUDA 12.0  
**Model:** `Qwen4-35B-A3B-Uncensored-v6-IQ3_S-GSQ.gguf` (~28 GB) · **Context:** `63,488` (62K) · **Workload:** Live multi-file OpenCode coding sessions up to 28K+ tokens

| Metric | Stock PolyStrata `v0.1.66` | `polystrata-4gb-boost` (`dp4a` MMQ + Preset) | Improvement |
|---|---|---|---|
| **Prefill Speed (6.9K cold prompt)** | `49–55 t/s` (`125 s`) | **`178–198 t/s`** (`~35–38 s`) | **3.6–4.0× faster** |
| **Sustained Thinking Decode** | `8.8–18.9 t/s` | **`~35 t/s` avg** | **~2–3× faster** |
| **Sustained Coding / Tool-Call Decode** | `16–28 t/s` | **`43–50 t/s`** (verified over 4,200+ tokens) | **~2× faster** |
| **PCIe Feed Throughput** | `5–65 MB/s` | **`6,350 MB/s`** (Gen3 x16) | Fully saturated |
| **System Swap Usage (16 GB RAM)** | `2.0 GB` (thrashing) | **`0.4 GB`** (`--ple-direct`) | **-80% swap** |
| **28K–256K Long-Context Stability** | OOM at 28K / `125` experts (`0.1 GB`) | **Full native `256K` (`262,144`) · `400` GPU experts · `5.0 / 15 GiB` RAM** | **4× context, zero OOM** |
| **GPU Temp / Power (Sustained)** | `74°C` / `39 W` | **`60–76°C` / `47–52 W`** | Cool, zero throttle |

---

## Requirements

- **OS:** Linux (Ubuntu / Debian / Arch / Fedora)
- **GPU:** NVIDIA GTX 1650 / 1650 Ti / 1660 / 1660 Super / 1660 Ti (`sm_75`, 4–6 GB VRAM) — also works on Pascal GTX 10-series with `CUDA_ARCH=61`
- **RAM:** 16 GB+ system RAM (with swap enabled for 28 GB+ MoE models)
- **Existing setup:** [PolyStrata](https://github.com/simplexai-labs/PolyStrata) cloned at `~/PolyStrata` with your model working
- **Build tools:** `git`, `cmake`, `ninja`, `g++`, `python3`, NVIDIA CUDA Toolkit (`nvcc` 12.x)

Install dependencies on Ubuntu/Debian:
```bash
sudo apt update && sudo apt install -y git cmake ninja-build build-essential python3 nvidia-cuda-toolkit
```

---

## Quick Start (One Command)

```bash
git clone https://github.com/Afaqraza12/polystrata-4gb-boost.git
cd polystrata-4gb-boost
chmod +x install.sh apply-preset.sh
./install.sh
```

Apply the 4 GB / **256K** preset to your model config JSON and start PolyStrata:
```bash
./apply-preset.sh ~/PolyStrata/terminal/strata-qwen4-qwen4-35b-a3b-uncensored-v6-iq3_s-gsq.json
~/PolyStrata/terminal/run-qwen4-qwen4-35b-a3b-uncensored-v6-iq3_s-gsq.sh
```

> **Optional overrides:**
> - Pascal GPUs (GTX 1060 / 1070 / 1080): `CUDA_ARCH=61 ./install.sh`
> - Tight RAM during `nvcc` build (< 16 GB): `JOBS=2 ./install.sh`
> - Prefer 62K or 128K context: `MAX_CTX=131072 ./apply-preset.sh <config.json>` (default is `262144` / 256K)
> - Prefer 8-bit KV instead of 4-bit KV: `KV_FMT=q8_0 ./apply-preset.sh <config.json>`
> - Custom PolyStrata directory: `POLY_DIR=/path/to/PolyStrata ./install.sh`

---

## Manual Step-by-Step Guide

### 1. Shallow-fetch the exact `llama.cpp` commit pinned by PolyStrata
```bash
COMMIT=$(awk '{print $1}' ~/PolyStrata/engine/third_party/ggml/VERSION.txt)
mkdir -p ~/llama.cpp && cd ~/llama.cpp
git init -q
git remote remove origin 2>/dev/null || true
git remote add origin https://github.com/ggml-org/llama.cpp.git
git fetch --depth 1 origin "$COMMIT"
git checkout -q FETCH_HEAD
```

### 2. Force native `dp4a` instead of Turing Tensor Core `IMMA` on `sm_75`
```bash
python3 - <<'PY'
import pathlib
p = pathlib.Path.home() / "llama.cpp/ggml/src/ggml-cuda/common.cuh"
s = p.read_text()
old1 = "#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING\n#define TURING_MMA_AVAILABLE"
new1 = "#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE\n#define TURING_MMA_AVAILABLE"
old2 = "return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING;"
new2 = "return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;"
assert old1 in s and old2 in s, "Expected Turing MMA guards not found"
p.write_text(s.replace(old1, new1, 1).replace(old2, new2, 1))
print("Patched common.cuh for GTX 16xx dp4a")
PY
```

### 3. Build `strata-poly` with `-DSTRATA_POLY_MMQ=ON`
```bash
cmake -S ~/PolyStrata/engine -B ~/PolyStrata/terminal/build-poly-mmq -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_POLY_MMQ=ON \
  -DSTRATA_GGML_DIR="$HOME/llama.cpp"

cmake --build ~/PolyStrata/terminal/build-poly-mmq --target strata-poly -j$(nproc)
```

### 4. Back up original binary and install the `dp4a` MMQ binary
```bash
pkill -f "serve/server.py" || true
pkill -f "strata-poly" || true
sleep 1
cp -n ~/PolyStrata/terminal/engine-poly/strata-poly ~/PolyStrata/terminal/engine-poly/strata-poly.orig
cp ~/PolyStrata/terminal/build-poly-mmq/strata-poly ~/PolyStrata/terminal/engine-poly/strata-poly
```

---

## Flag Reference (`4 GB VRAM · 16 GB RAM · Up to 256K Context`)

See [`presets/4gb-256k-q4kv.json`](presets/4gb-256k-q4kv.json) (default full native **256K** — `5.0/15 GiB RAM`, `400 GPU experts`, `504 MiB swap`, zero VRAM growth thanks to Qwen4 hybrid GDN + pinned RAM KV), [`presets/4gb-62k-q4kv.json`](presets/4gb-62k-q4kv.json), and [`presets/4gb-62k-q8kv.json`](presets/4gb-62k-q8kv.json).

| Flag | Purpose |
|---|---|
| `--kv q4_0` | 4-bit KV cache (~4× smaller than FP16). Swap to `q8_0` if you prefer 8-bit KV. |
| `--kv-block-cache 1024` | Keeps full KV in pinned RAM behind a bounded 1024-block VRAM cache, leaving VRAM free for experts. |
| `--kv-block-stage-above 0` | **Critical for 28K–62K context on 4 GB VRAM:** prevents prefill from expanding the entire KV cache into VRAM and throwing `no VRAM for a prompt's buffers`. |
| `--vram-reserve-mib 256` | Keeps a clean 256 MiB safety margin instead of 512–1024 MiB default. |
| `--vram-pool` | Allocates VRAM once in 2 MiB VMM blocks to eliminate fragmentation. |
| `--ple-direct` | Streams Qwen4's PLE n-gram table directly from disk (~100 MB cache) instead of `mmap`-ing GBs into 16 GB RAM. |
| `--cold-lut` | T-MAC bit-plane CPU kernels for experts that miss VRAM. |
| `--defer-rank 3` | Overlaps lowest-weight CPU-missed experts asynchronously with the next layer. |
| `--prompt-batch 512` + `--stage-ahead 256` + `--stage-ring 1` + `--stage-next 1` + `--stage-read-mib 512` + `--prefill-prefetch` | Pipelined double-buffered PCIe staging sized safely for 4 GB VRAM. |
| `--pin-workers auto` | Pins CPU worker threads to physical cores on Linux. |

---

## Coding Agent Tips (OpenCode / Hermes Agent)

Single-slot local servers lose their entire KV prefix cache if an agent sends background "generate chat title" requests to the same endpoint.
- **OpenCode (`~/.config/opencode/opencode.json`):** set `"small_model"` to a lightweight or cloud model and `"timeout": 600000` on your local provider so Turn 1 never times out and Turns 2+ hit **80–99% KV cache reuse** (~1–3s latency).
- **MCP Servers:** disable huge 100+ tool MCP bundles when running a 62K local model so tool schemas don't eat the context window.

---

## Rollback

Restore the original `strata-poly` binary and JSON config anytime:
```bash
cp ~/PolyStrata/terminal/engine-poly/strata-poly.orig ~/PolyStrata/terminal/engine-poly/strata-poly
cp ~/PolyStrata/terminal/strata-qwen4-*.json.bak ~/PolyStrata/terminal/strata-qwen4-qwen4-35b-a3b-uncensored-v6-iq3_s-gsq.json
```

## Credits
- Built for [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata) + [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- Inspired by the `r/LowEndLocalAI` GTX 1650 `dp4a` MMQ findings

## License
MIT — see [LICENSE](LICENSE).
