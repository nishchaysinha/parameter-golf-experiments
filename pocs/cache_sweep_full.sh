#!/usr/bin/env bash
# Cache α sweep on the trained 21M baseline, plus a window sweep at the best α.
# Eval-only on full_baseline.npz; no retraining.
set -euo pipefail
ROOT="/Users/nishchaysinha/mLLM"; cd "$ROOT"
PY="${PY:-/Users/nishchaysinha/mLLM/venv/bin/python}"
export PYTHONUNBUFFERED=1
CKPT="$ROOT/pocs/ckpts/full_baseline.npz"

if [[ ! -f "$CKPT" ]]; then
  echo "missing $CKPT; train Phase 1 first"; exit 1
fi

echo "=== α sweep at window=512 ==="
for A in 0.0 0.025 0.05 0.1 0.15 0.2 0.3; do
  TAG="full_alpha_${A}_w512" \
  POC=baseline SEED=42 LAYERS=11 MODEL_DIM=416 HEADS=8 KV_HEADS=4 MLP_MULT=4 \
  SEQ_LEN=2048 STEPS=5000 ROPE_DIMS=16 SOFTCAP=30.0 \
  EVAL_BATCHES=64 EVAL_BATCH_SIZE=4 \
  EVAL_CACHE=1 EVAL_CACHE_ALPHA="$A" CACHE_WINDOW=512 \
  LOAD_CKPT="$CKPT" SKIP_TRAIN=1 \
  "$PY" pocs/train_full.py 2>&1 | grep -E "no_cache|with_cache|TAG"
done

echo
echo "=== summary (α sweep) ==="
"$PY" - <<'EOF'
import json, glob
files = sorted(glob.glob("pocs/results/full_alpha_*.full.json"))
print(f"{'tag':>26} {'bpb_no_cache':>14} {'bpb_with_cache':>16} {'Δ':>10}")
for f in files:
    j = json.load(open(f))
    nc = j['val_bpb_no_cache']; wc = j['val_bpb_with_cache']
    d = wc - nc if (wc is not None and nc is not None) else None
    print(f"{j['tag']:>26} {nc:>14.4f} "
          f"{wc:>16.4f} "
          f"{d:>+10.4f}")
EOF
