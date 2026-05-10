#!/usr/bin/env bash
# Sequentially run the POC head-to-heads, all native MLX.
# Bigram table is built once on first run and reused across the 3 training POCs.
set -euo pipefail

ROOT="/Users/nishchaysinha/mLLM"
cd "$ROOT"

PY="${PY:-/Users/nishchaysinha/mLLM/venv/bin/python}"
export PYTHONUNBUFFERED=1
SEED="${SEED:-42}"
STEPS="${STEPS:-400}"

ART="$ROOT/pocs/artifacts/bigram_log_prob.npy"
if [[ ! -f "$ART" ]]; then
  echo "=== prep: build bigram table (one-shot) ==="
  "$PY" pocs/build_bigram.py --shards 8
else
  echo "=== prep: bigram table already exists at $ART (skipping build) ==="
fi

echo
echo "=== train baseline ==="
POC=baseline TAG=baseline SEED="$SEED" STEPS="$STEPS" "$PY" pocs/train_mlx.py

echo
echo "=== train bigram_residual ==="
POC=bigram_residual TAG=bigram_residual SEED="$SEED" STEPS="$STEPS" "$PY" pocs/train_mlx.py

echo
echo "=== train token_reweight ==="
POC=token_reweight TAG=token_reweight SEED="$SEED" STEPS="$STEPS" "$PY" pocs/train_mlx.py

echo
echo "=== eval-only POC #3: baseline + in-context cache ==="
POC=baseline TAG=baseline_cache SEED="$SEED" STEPS="$STEPS" \
  EVAL_CACHE=1 EVAL_CACHE_ALPHA=0.3 CACHE_DECAY=0.99 \
  "$PY" pocs/train_mlx.py

echo
echo "=== summary ==="
"$PY" - <<'EOF'
import json, glob
files = sorted(glob.glob("pocs/results/*.json"))
print(f"{'tag':>20} {'val_bpb':>10} {'val_nll':>10} {'train_loss':>12} {'sec':>6}")
for f in files:
    j = json.loads(open(f).read())
    print(f"{j['tag']:>20} {j['val_bpb']:>10.4f} {j['val_nats_per_tok']:>10.4f} "
          f"{j['final_train_loss']:>12.4f} {int(j['elapsed_sec']):>6}")
EOF
