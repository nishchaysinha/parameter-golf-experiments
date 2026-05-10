"""Modified Kneser-Ney bigram + Stupid Backoff trigram.

Outputs:
  pocs/artifacts/bigram_kn_log_prob.npy    (V, V) log p_KN(next | prev)
  pocs/artifacts/trigram_sb_dense.npz       sparse trigram counts + log_alpha

Scoring under Stupid Backoff:
  s(w | prev1, prev2) = c(prev1,prev2,w)/c(prev1,prev2) if c(...) > 0
                      = 0.4 * p_KN(w | prev2)            if backoff to bigram
The log of this score is added as a logit bias. Stupid Backoff isn't a
proper PMF but the gradients work (it's the standard trick from Brants 2007).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.data import VOCAB_SIZE, load_shard, shard_paths

ART = Path(__file__).resolve().parent / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
V = VOCAB_SIZE


def build_kn_bigram(shards, D=0.75):
    """Modified Kneser-Ney bigram. Returns (V, V) log p_KN(next | prev)."""
    print(f"KN bigram: shards={shards} D={D}")
    bg = np.zeros((V, V), dtype=np.int64)
    ug = np.zeros(V, dtype=np.int64)
    t0 = time.time()
    paths = shard_paths("train")[:shards]
    for i, p in enumerate(paths):
        t = load_shard(p).astype(np.int64)
        ug += np.bincount(t, minlength=V).astype(np.int64)
        bg_flat = np.bincount(t[:-1] * V + t[1:], minlength=V * V).astype(np.int64)
        bg += bg_flat.reshape(V, V)
        print(f"  shard {i}: tokens={len(t):,}  elapsed={time.time()-t0:.1f}s")

    # Continuation count: N1+(*, w) = number of distinct prev contexts that w follows.
    # = number of nonzero entries in column w of bg.
    cont_count = (bg > 0).sum(axis=0).astype(np.float64)  # (V,)
    cont_total = cont_count.sum()
    p_continuation = cont_count / max(cont_total, 1.0)  # backoff distribution

    # KN bigram: p_KN(w | prev) = max(c(prev,w) - D, 0)/c(prev)
    #                          + λ(prev) * p_continuation(w)
    # λ(prev) = D * N1+(prev, *) / c(prev)
    #        = D * (number of distinct w with c(prev,w)>0) / c(prev)
    n1plus_prev = (bg > 0).sum(axis=1).astype(np.float64)  # (V,)
    c_prev = bg.sum(axis=1).astype(np.float64)             # (V,)

    # Avoid div-by-0
    safe_c_prev = np.maximum(c_prev, 1.0)
    discounted = np.maximum(bg.astype(np.float64) - D, 0.0)  # (V, V)
    main = discounted / safe_c_prev[:, None]                  # (V, V)
    lam = (D * n1plus_prev) / safe_c_prev                    # (V,)
    backoff = lam[:, None] * p_continuation[None, :]         # (V, V)
    p_kn = main + backoff                                    # (V, V)

    # For prevs never seen, fall back to pure continuation.
    unseen_prev = (c_prev == 0)
    if unseen_prev.any():
        p_kn[unseen_prev] = p_continuation[None, :]

    # Floor and log
    p_kn = np.maximum(p_kn, 1e-12)
    log_kn = np.log(p_kn).astype(np.float32)

    # Sanity: rows should sum to 1
    sums = p_kn.sum(axis=1)
    print(f"  row sum stats: min={sums.min():.4f}  mean={sums.mean():.4f}  max={sums.max():.4f}")
    return log_kn, bg, ug


def build_sb_trigram(shards, top_k=16384):
    """Sparse top-K trigram counts (no smoothing — used as raw count for SB).

    Returns:
      keys[T]    uint32 packed (prev1<<16)|prev2 (or 0xFFFFFFFF empty)
      counts[T, V]  int32 raw counts
      table_size  int (power of 2)
    """
    print(f"SB trigram: shards={shards} top_k={top_k}")
    paths = shard_paths("train")[:shards]
    # Use (prev1 << 16) | prev2 packing for consistency with lookup code.
    KSPACE = 1 << 32
    # We can't bincount over 4 billion keys; instead use a dict/Counter for top-k seek.
    # Approach: stream shards, keep a Counter only of keys that are getting frequent.
    # Simpler: still bincount over 1024*1024 = 1M cells using the (prev1*V+prev2)
    # space *during counting*, but then translate to the (prev1<<16|prev2) key for storage.
    ctx_counts = np.zeros(V * V, dtype=np.int64)
    t0 = time.time()
    for i, p in enumerate(paths):
        t = load_shard(p).astype(np.int64)
        ctx = t[:-2] * V + t[1:-1]   # counting space
        ctx_counts += np.bincount(ctx, minlength=V * V).astype(np.int64)
        print(f"  shard {i}: ctx counts elapsed={time.time()-t0:.1f}s")
    top_count_idx = np.argsort(-ctx_counts)[:top_k]
    coverage = ctx_counts[top_count_idx].sum() / max(ctx_counts.sum(), 1)
    print(f"  selected top-{top_k}; coverage={coverage:.3f}")
    # Translate to lookup-key space: top_lookup_keys[i] = (prev1<<16) | prev2
    prev1_arr = (top_count_idx // V).astype(np.uint64)
    prev2_arr = (top_count_idx %  V).astype(np.uint64)
    top_lookup_keys = ((prev1_arr << 16) | prev2_arr).astype(np.uint32)

    cond = np.zeros((top_k, V), dtype=np.int64)
    ctx_to_idx = -np.ones(V * V, dtype=np.int32)
    ctx_to_idx[top_count_idx] = np.arange(top_k, dtype=np.int32)
    for p in paths:
        t = load_shard(p).astype(np.int64)
        ctx = t[:-2] * V + t[1:-1]
        nxt = t[2:]
        idx = ctx_to_idx[ctx]
        keep = idx >= 0
        np.add.at(cond, (idx[keep], nxt[keep]), 1)

    # Pack into hash table (linear probing, capacity 2*top_k power of 2)
    table_size = 1
    while table_size < top_k * 2:
        table_size *= 2
    keys = np.full(table_size, 0xFFFFFFFF, dtype=np.uint32)
    counts = np.zeros((table_size, V), dtype=np.int32)
    for i in range(top_k):
        lookup_key = int(top_lookup_keys[i])
        h = (lookup_key * 2654435761) & (table_size - 1)
        while keys[h] != 0xFFFFFFFF:
            h = (h + 1) & (table_size - 1)
        keys[h] = np.uint32(lookup_key)
        counts[h] = cond[i].astype(np.int32)
    print(f"  table_size={table_size}")
    return keys, counts, table_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--trigram-shards", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=16384)
    ap.add_argument("--D", type=float, default=0.75)
    args = ap.parse_args()

    log_kn, bg, ug = build_kn_bigram(args.shards, D=args.D)
    np.save(ART / "bigram_kn_log_prob.npy", log_kn)
    print(f"wrote bigram_kn_log_prob.npy  shape={log_kn.shape}  size={log_kn.nbytes/1e6:.2f} MB")

    keys, counts, tsz = build_sb_trigram(args.trigram_shards, top_k=args.top_k)
    np.savez(ART / "trigram_sb_dense.npz", keys=keys, counts=counts,
             table_size=np.int64(tsz))
    sb_size = (keys.nbytes + counts.nbytes) / 1e6
    print(f"wrote trigram_sb_dense.npz  size={sb_size:.2f} MB")


if __name__ == "__main__":
    main()
