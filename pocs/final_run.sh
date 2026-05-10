#!/usr/bin/env bash
# Final 10K-step run + comprehensive eval (4 add-on combinations).
# Architecture and add-ons locked in from POC suite + scale tests.
set -euo pipefail
ROOT="/Users/nishchaysinha/mLLM"; cd "$ROOT"
PY="${PY:-/Users/nishchaysinha/mLLM/venv/bin/python}"
export PYTHONUNBUFFERED=1
SEED="${SEED:-42}"
CKPT="$ROOT/pocs/ckpts/full_final.npz"

# Sanity: artifacts present
[[ -f pocs/artifacts/bigram_log_prob.npy    ]] || { echo "missing bigram_log_prob.npy"; exit 1; }
[[ -f pocs/artifacts/bigram_kn_log_prob.npy ]] || { echo "missing bigram_kn_log_prob.npy"; exit 1; }
[[ -f pocs/artifacts/trigram_sb_dense.npz   ]] || { echo "missing trigram_sb_dense.npz"; exit 1; }

ARCH="LAYERS=11 MODEL_DIM=416 HEADS=8 KV_HEADS=4 MLP_MULT=4
      SEQ_LEN=2048 BATCH_TOKENS=8192 ROPE_DIMS=16 SOFTCAP=30.0
      WARMUP_STEPS=50 WARMDOWN_FRAC=0.15 MIN_LR_FRAC=0.1
      EVAL_BATCHES=64 EVAL_BATCH_SIZE=4 SEED=$SEED"

echo "============================================================"
echo "TRAIN: baseline 11L x 416d, 10000 steps, 32 train shards"
echo "============================================================"
env $ARCH \
  POC=baseline TAG="full_final" STEPS=10000 TRAIN_SHARDS=32 \
  VAL_EVERY=1000 \
  EVAL_CACHE=0 \
  SAVE_CKPT="$CKPT" \
  "$PY" pocs/train_full.py

echo
echo "============================================================"
echo "EVAL: no add-on (sanity reproduction)"
echo "============================================================"
env $ARCH \
  POC=baseline TAG="final_eval_plain" STEPS=10000 \
  LOAD_CKPT="$CKPT" SKIP_TRAIN=1 \
  EVAL_CACHE=0 EVAL_TRIGRAM=0 \
  "$PY" pocs/train_full.py 2>&1 | grep -E "no_cache|with_cache"

echo
echo "============================================================"
echo "EVAL: + cache α=0.1, window=512"
echo "============================================================"
env $ARCH \
  POC=baseline TAG="final_eval_cache" STEPS=10000 \
  LOAD_CKPT="$CKPT" SKIP_TRAIN=1 \
  EVAL_CACHE=1 EVAL_CACHE_ALPHA=0.1 CACHE_WINDOW=512 \
  EVAL_TRIGRAM=0 \
  "$PY" pocs/train_full.py 2>&1 | grep -E "no_cache|with_cache"

echo
echo "============================================================"
echo "EVAL: + SB-trigram α=0.05 (no cache)"
echo "============================================================"
env $ARCH \
  POC=baseline TAG="final_eval_trigram" STEPS=10000 \
  LOAD_CKPT="$CKPT" SKIP_TRAIN=1 \
  EVAL_CACHE=0 EVAL_TRIGRAM=1 EVAL_TRIGRAM_ALPHA=0.05 \
  "$PY" pocs/train_full.py 2>&1 | grep -E "no_cache|with_cache"

echo
echo "============================================================"
echo "EVAL: + cache α=0.1 + trigram α=0.05 (stacked)"
echo "============================================================"
env $ARCH \
  POC=baseline TAG="final_eval_stack" STEPS=10000 \
  LOAD_CKPT="$CKPT" SKIP_TRAIN=1 \
  EVAL_CACHE=1 EVAL_CACHE_ALPHA=0.1 CACHE_WINDOW=512 \
  EVAL_TRIGRAM=1 EVAL_TRIGRAM_ALPHA=0.05 \
  "$PY" pocs/train_full.py 2>&1 | grep -E "no_cache|with_cache"

echo
echo "============================================================"
echo "FINAL SUMMARY"
echo "============================================================"
"$PY" - <<'EOF'
import json, glob
files = sorted(glob.glob("pocs/results/final_eval_*.full.json"))
print(f"{'tag':>26} {'bpb_no_cache':>14} {'bpb_with_cache':>16}")
for f in files:
    j = json.load(open(f))
    nc = j['val_bpb_no_cache']
    wc = j.get('val_bpb_with_cache')
    print(f"{j['tag']:>26} {nc:>14.4f} "
          f"{(wc if wc is not None else float('nan')):>16.4f}")
EOF
