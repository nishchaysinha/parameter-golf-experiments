#!/usr/bin/env bash
# Full-scale run: 12L x 512d, seq=2048, 5000 steps.
# Phase 1: train baseline (with periodic val) -> save ckpt -> eval +/- cache
# Phase 2: train bigram_residual_gated -> save ckpt -> eval +/- cache
# Phase 1 alone is ~6-9 hours on M-series. Phase 2 same. Sequential.
set -euo pipefail
ROOT="/Users/nishchaysinha/mLLM"; cd "$ROOT"
PY="${PY:-/Users/nishchaysinha/mLLM/venv/bin/python}"
export PYTHONUNBUFFERED=1
SEED="${SEED:-42}"
CKPT_DIR="$ROOT/pocs/ckpts"
mkdir -p "$CKPT_DIR" "$ROOT/pocs/results"

# Sanity: bigram artifact must exist (built earlier in suite run).
if [[ ! -f pocs/artifacts/bigram_log_prob.npy ]]; then
  echo "missing bigram artifact; building (one-shot)..."
  "$PY" pocs/build_bigram.py --shards 8
fi

PHASE="${PHASE:-1}"   # 1 = baseline only, 2 = residual only, all = both

run_baseline() {
  echo "============================================================"
  echo "PHASE 1: baseline  (11L x 416d, ~21M params @ int6 = 15.75 MB)"
  echo "============================================================"
  POC=baseline TAG="full_baseline" SEED="$SEED" \
    LAYERS=11 MODEL_DIM=416 HEADS=8 KV_HEADS=4 MLP_MULT=4 \
    SEQ_LEN=2048 BATCH_TOKENS=8192 STEPS=5000 \
    WARMUP_STEPS=50 WARMDOWN_FRAC=0.15 MIN_LR_FRAC=0.1 \
    ROPE_DIMS=16 SOFTCAP=30.0 TRAIN_SHARDS=16 VAL_EVERY=500 \
    EVAL_CACHE=1 EVAL_CACHE_ALPHA=0.3 CACHE_WINDOW=512 \
    EVAL_BATCHES=64 EVAL_BATCH_SIZE=4 \
    SAVE_CKPT="$CKPT_DIR/full_baseline.npz" \
    "$PY" pocs/train_full.py
}

run_residual() {
  echo "============================================================"
  echo "PHASE 2: bigram_residual_gated  (same arch, ~21M)"
  echo "============================================================"
  POC=bigram_residual_gated TAG="full_residual_gated" SEED="$SEED" \
    LAYERS=11 MODEL_DIM=416 HEADS=8 KV_HEADS=4 MLP_MULT=4 \
    SEQ_LEN=2048 BATCH_TOKENS=8192 STEPS=5000 \
    WARMUP_STEPS=50 WARMDOWN_FRAC=0.15 MIN_LR_FRAC=0.1 \
    ROPE_DIMS=16 SOFTCAP=30.0 TRAIN_SHARDS=16 VAL_EVERY=500 \
    EVAL_CACHE=1 EVAL_CACHE_ALPHA=0.3 CACHE_WINDOW=512 \
    EVAL_BATCHES=64 EVAL_BATCH_SIZE=4 \
    SAVE_CKPT="$CKPT_DIR/full_residual_gated.npz" \
    "$PY" pocs/train_full.py
}

case "$PHASE" in
  1) run_baseline ;;
  2) run_residual ;;
  all) run_baseline; run_residual ;;
  *) echo "unknown PHASE=$PHASE"; exit 1 ;;
esac

echo
echo "=== summary ==="
"$PY" - <<'EOF'
import json, glob
files = sorted(glob.glob("pocs/results/*.full.json"))
print(f"{'tag':>32} {'params(M)':>10} {'bpb_nocache':>12} {'bpb_cache':>12} {'min':>6}")
for f in files:
    j = json.load(open(f))
    print(f"{j['tag']:>32} {j['params_million']:>10.2f} "
          f"{j['val_bpb_no_cache']:>12.4f} "
          f"{(j['val_bpb_with_cache'] if j['val_bpb_with_cache'] is not None else float('nan')):>12.4f} "
          f"{int(j['elapsed_sec']/60):>6}")
EOF
