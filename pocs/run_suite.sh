#!/usr/bin/env bash
# Full POC suite: A1, A2, B1, C1, C2, C3, D1, D2, D3, E1.
# Reuses checkpoints across α/window sweeps to save compute.
set -euo pipefail

ROOT="/Users/nishchaysinha/mLLM"
cd "$ROOT"
PY="${PY:-/Users/nishchaysinha/mLLM/venv/bin/python}"
export PYTHONUNBUFFERED=1

SEED="${SEED:-42}"
STEPS="${STEPS:-400}"
CKPT_DIR="$ROOT/pocs/ckpts"
mkdir -p "$CKPT_DIR" "$ROOT/pocs/results"

echo "============================================================"
echo "PREP"
echo "============================================================"
if [[ ! -f pocs/artifacts/bigram_log_prob.npy ]]; then
  "$PY" pocs/build_bigram.py --shards 8
fi
if [[ ! -f pocs/artifacts/trigram_table.npz ]]; then
  echo "--- build trigram (top-8K hashed) ---"
  "$PY" pocs/build_trigram.py --shards 4 --top-k 8192
fi

echo
echo "============================================================"
echo "C3: pure-prior eval (no model)"
echo "============================================================"
"$PY" pocs/pure_prior_eval.py

echo
echo "============================================================"
echo "TRAIN baseline (saved checkpoint reused for A1, A2, B1)"
echo "============================================================"
SAVE_CKPT="$CKPT_DIR/baseline.npz" \
POC=baseline TAG=baseline SEED="$SEED" STEPS="$STEPS" \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "TRAIN bigram_residual (saved for B1 stack)"
echo "============================================================"
SAVE_CKPT="$CKPT_DIR/bigram_residual.npz" \
POC=bigram_residual TAG=bigram_residual SEED="$SEED" STEPS="$STEPS" \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "A1: cache alpha sweep on baseline ckpt (eval-only)"
echo "============================================================"
for A in 0.1 0.2 0.3 0.5 0.7 1.0; do
  LOAD_CKPT="$CKPT_DIR/baseline.npz" SKIP_TRAIN=1 \
  POC=baseline TAG="A1_cache_alpha_${A}" SEED="$SEED" \
  EVAL_CACHE=1 EVAL_CACHE_ALPHA="$A" \
    "$PY" pocs/train_mlx.py
done

echo
echo "============================================================"
echo "A2: cache window sweep on baseline ckpt (eval-only) at best alpha"
echo "============================================================"
for W in 128 256 512 1024; do
  LOAD_CKPT="$CKPT_DIR/baseline.npz" SKIP_TRAIN=1 \
  POC=baseline TAG="A2_cache_window_${W}" SEED="$SEED" \
  EVAL_CACHE=1 EVAL_CACHE_ALPHA=0.3 CACHE_WINDOW="$W" \
    "$PY" pocs/train_mlx.py
done

echo
echo "============================================================"
echo "B1: bigram_residual + in-context cache (eval-only on residual ckpt)"
echo "============================================================"
LOAD_CKPT="$CKPT_DIR/bigram_residual.npz" SKIP_TRAIN=1 \
POC=bigram_residual TAG="B1_residual_plus_cache" SEED="$SEED" \
EVAL_CACHE=1 EVAL_CACHE_ALPHA=0.3 \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "C1: wrong-bigram control"
echo "============================================================"
POC=bigram_residual_wrong TAG="C1_bigram_wrong" SEED="$SEED" STEPS="$STEPS" \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "C2: unigram-residual"
echo "============================================================"
POC=unigram_residual TAG="C2_unigram_residual" SEED="$SEED" STEPS="$STEPS" \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "D1: lookahead t+2 aux head"
echo "============================================================"
POC=lookahead TAG="D1_lookahead" SEED="$SEED" STEPS="$STEPS" \
  LOOKAHEAD_AUX=0.1 \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "D2: trigram_residual"
echo "============================================================"
POC=trigram_residual TAG="D2_trigram_residual" SEED="$SEED" STEPS="$STEPS" \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "D3: gated bigram-residual"
echo "============================================================"
POC=bigram_residual_gated TAG="D3_bigram_gated" SEED="$SEED" STEPS="$STEPS" \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "E1: scale preview at 12L x 512d (baseline + residual)"
echo "============================================================"
POC=baseline TAG="E1_scale_baseline" SEED="$SEED" STEPS="$STEPS" \
  LAYERS=12 MODEL_DIM=512 HEADS=8 \
  "$PY" pocs/train_mlx.py
POC=bigram_residual TAG="E1_scale_residual" SEED="$SEED" STEPS="$STEPS" \
  LAYERS=12 MODEL_DIM=512 HEADS=8 \
  "$PY" pocs/train_mlx.py

echo
echo "============================================================"
echo "SUMMARY"
echo "============================================================"
"$PY" - <<'EOF'
import json, glob, os
files = sorted(glob.glob("pocs/results/*.json"))
print(f"{'tag':>32} {'val_bpb':>10} {'val_nll':>10} {'sec':>6}")
for f in files:
    j = json.loads(open(f).read())
    if "runs" in j:
        # pure_priors.json
        for r in j["runs"]:
            print(f"{r['tag']:>32} {r['val_bpb']:>10.4f} {r['val_nats_per_tok']:>10.4f} "
                  f"{'-':>6}")
        continue
    print(f"{j['tag']:>32} {j['val_bpb']:>10.4f} {j['val_nats_per_tok']:>10.4f} "
          f"{int(j.get('elapsed_sec') or 0):>6}")
EOF
