#!/usr/bin/env bash
# Engineered prior at eval (SB trigram + KN bigram backoff) on the trained 21M baseline.
set -euo pipefail
ROOT="/Users/nishchaysinha/mLLM"; cd "$ROOT"
PY="${PY:-/Users/nishchaysinha/mLLM/venv/bin/python}"
export PYTHONUNBUFFERED=1
CKPT="$ROOT/pocs/ckpts/full_baseline.npz"
[[ -f "$CKPT" ]] || { echo "missing $CKPT"; exit 1; }

run_one() {
  POC=baseline SEED=42 LAYERS=11 MODEL_DIM=416 HEADS=8 KV_HEADS=4 MLP_MULT=4 \
  SEQ_LEN=2048 STEPS=5000 ROPE_DIMS=16 SOFTCAP=30.0 \
  EVAL_BATCHES=64 EVAL_BATCH_SIZE=4 \
  LOAD_CKPT="$CKPT" SKIP_TRAIN=1 \
  TAG="$1" EVAL_TRIGRAM="$2" EVAL_TRIGRAM_ALPHA="$3" \
  EVAL_CACHE="$4" EVAL_CACHE_ALPHA="$5" CACHE_WINDOW=512 \
  "$PY" pocs/train_full.py 2>&1
}

echo "=== TRIGRAM_ALPHA sweep, cache OFF ==="
for TA in 0.0 0.05 0.1 0.15 0.2 0.3; do
  run_one "full_tri_${TA}_nocache" 1 "$TA" 0 0 | grep -E "no_cache" | head -1
done

echo
echo "=== TRIGRAM_ALPHA sweep, cache ON (α=0.1, win=512) ==="
for TA in 0.0 0.05 0.1 0.15 0.2; do
  run_one "full_tri_${TA}_cache" 1 "$TA" 1 0.1 | grep -E "with_cache" | head -1
done

echo
echo "=== summary ==="
"$PY" - <<'EOF'
import json, glob
files = sorted(glob.glob("pocs/results/full_tri_*.full.json"))
print(f"{'tag':>30} {'bpb_no_cache':>14} {'bpb_with_cache':>16}")
for f in files:
    j = json.load(open(f))
    nc = j['val_bpb_no_cache']
    wc = j.get('val_bpb_with_cache')
    print(f"{j['tag']:>30} {nc:>14.4f} {(wc if wc is not None else float('nan')):>16.4f}")
EOF
