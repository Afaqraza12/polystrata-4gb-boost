#!/usr/bin/env bash
set -euo pipefail

CFG="${1:-}"
KV_FMT="${KV_FMT:-q4_0}"
MAX_CTX="${MAX_CTX:-262144}"

if [[ -z "$CFG" || ! -f "$CFG" ]]; then
  echo "Usage: [KV_FMT=q4_0|q8_0] [MAX_CTX=63488|131072|262144] ./apply-preset.sh <path-to-strata-model.json>"
  exit 1
fi

if [[ ! -f "${CFG}.bak" ]]; then
  cp "$CFG" "${CFG}.bak"
  echo "[ok] Backed up -> ${CFG}.bak"
fi

python3 - "$CFG" "$KV_FMT" "$MAX_CTX" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
kv_fmt = sys.argv[2]
max_ctx = sys.argv[3]
d = json.loads(p.read_text())

old_args = d.get("args", [])
def get_flag(name):
    if name in old_args:
        idx = old_args.index(name)
        if idx + 1 < len(old_args):
            return old_args[idx + 1]
    return None

model = get_flag("--model")
profile = get_flag("--expert-profile")
assert model, "Could not find --model in existing JSON args"

new_args = ["--model", model, "--max-context", max_ctx]
if profile:
    new_args += ["--expert-profile", profile]

new_args += [
    "--kv", kv_fmt,
    "--kv-block-cache", "1024",
    "--kv-block-stage-above", "0",
    "--vram-reserve-mib", "256",
    "--vram-pool",
    "--ple-direct",
    "--cold-lut",
    "--defer-rank", "3",
    "--pin-workers", "auto",
    "--prompt-batch", "512",
    "--stage-ahead", "256",
    "--stage-ring", "1",
    "--stage-next", "1",
    "--stage-read-mib", "512",
    "--prefill-prefetch",
]
d["args"] = new_args
p.write_text(json.dumps(d, indent=1))
print(f"[ok] Applied 4GB/{max_ctx} preset (KV={kv_fmt}) -> {p}")
PY
