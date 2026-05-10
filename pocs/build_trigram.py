"""Build a sparse hashed trigram log-prob table.

Output: pocs/artifacts/trigram_table.npz
  keys[bucket]     uint32  packed (prev1 << 16) | prev2, 0xFFFFFFFF empty
  log_prob[bucket] float32  shape (table_size, V) conditional log-probs

We only keep the top-K most frequent (prev1, prev2) contexts; everything else
falls back to the bigram (returned as zero bias by the lookup => no change).

Linear-probing hash with capacity = next power of two >= K * 2.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.data import VOCAB_SIZE, load_shard, shard_paths

ART = Path(__file__).resolve().parent / "artifacts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=8192,
                    help="number of (prev1, prev2) contexts to retain")
    ap.add_argument("--out", default=str(ART / "trigram_table.npz"))
    args = ap.parse_args()

    V = VOCAB_SIZE
    paths = shard_paths("train")[: args.shards]
    print(f"using {len(paths)} train shards, top-K = {args.top_k}")

    # First pass: count (prev1, prev2) frequencies. Bigram-of-bigrams.
    # Memory: V*V int32 = 4 MB; doable.
    ctx_counts = np.zeros(V * V, dtype=np.int64)
    t0 = time.time()
    for p in paths:
        t = load_shard(p).astype(np.int64)
        ctx = t[:-2] * V + t[1:-1]  # (prev1 * V + prev2)
        ctx_counts += np.bincount(ctx, minlength=V * V).astype(np.int64)
    print(f"context counts: {time.time()-t0:.1f}s  nonzero={int((ctx_counts>0).sum()):,}")

    # Pick top-K contexts by frequency.
    top = np.argsort(-ctx_counts)[: args.top_k]
    print(f"selected top-{args.top_k}; total mass covered: "
          f"{ctx_counts[top].sum() / ctx_counts.sum():.3f}")

    # Second pass: count next-token counts conditional on each top context.
    top_set = {int(c): i for i, c in enumerate(top)}
    cond_counts = np.zeros((args.top_k, V), dtype=np.int64)
    t0 = time.time()
    for p in paths:
        t = load_shard(p).astype(np.int64)
        ctx = t[:-2] * V + t[1:-1]
        nxt = t[2:]
        # mask positions whose context is one of the top-K
        # Use a lookup vector: ctx_to_idx[ctx_code] = idx or -1
        ctx_to_idx = -np.ones(V * V, dtype=np.int32)
        idx_arr = np.array(list(top_set.values()), dtype=np.int32)
        key_arr = np.array(list(top_set.keys()), dtype=np.int64)
        ctx_to_idx[key_arr] = idx_arr
        idx = ctx_to_idx[ctx]
        keep = idx >= 0
        # accumulate
        np.add.at(cond_counts, (idx[keep], nxt[keep]), 1)
    print(f"conditional counts: {time.time()-t0:.1f}s")

    # Compute log p_smoothed(next | top context). Fall back to uniform with alpha=10.
    alpha = 10.0
    row = cond_counts.astype(np.float64)
    row_total = row.sum(axis=1, keepdims=True)
    smoothed = (row + alpha / V) / (row_total + alpha)
    log_prob = np.log(np.maximum(smoothed, 1e-12)).astype(np.float32)

    # Build hash table.
    table_size = 1
    while table_size < args.top_k * 2:
        table_size *= 2
    keys = np.full(table_size, 0xFFFFFFFF, dtype=np.uint32)
    log_prob_table = np.zeros((table_size, V), dtype=np.float32)
    for i, c in enumerate(top):
        key = int(c)
        h = (key * 2654435761) & (table_size - 1)
        while keys[h] != 0xFFFFFFFF:
            h = (h + 1) & (table_size - 1)
        keys[h] = np.uint32(key)
        log_prob_table[h] = log_prob[i]

    print(f"hash table size = {table_size}  load = {args.top_k/table_size:.2f}")
    np.savez(args.out, keys=keys, log_prob=log_prob_table,
             table_size=np.int64(table_size))
    print(f"wrote {args.out}  size={Path(args.out).stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
