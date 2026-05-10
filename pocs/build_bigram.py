"""Build a bigram log-prob table from training shards.

Output: /Users/nishchaysinha/mLLM/pocs/artifacts/bigram_log_prob.npy
        shape (V, V) float32, indexed [prev, next], log p_smoothed(next | prev)

Smoothing: add-one Laplace on top of empirical bigrams, with a backoff to the
unigram for previous tokens that have <100 observations. (Robust enough for a
small vocab; we're not optimizing the prior, just sanity-floor it.)

Runs CPU-only. Designed to be containerizable: see pocs/docker/Dockerfile.prep.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Allow importing the lib package whether we're running natively or in Docker.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.data import VOCAB_SIZE, load_shard, shard_paths

ART_DIR = Path(__file__).resolve().parent / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=8,
                    help="number of train shards to use (clamped to available)")
    ap.add_argument("--out", default=str(ART_DIR / "bigram_log_prob.npy"))
    ap.add_argument("--unigram-out", default=str(ART_DIR / "unigram_log_prob.npy"))
    args = ap.parse_args()

    V = VOCAB_SIZE
    paths = shard_paths("train")
    if not paths:
        sys.exit("no train shards on disk")
    paths = paths[: args.shards]
    print(f"using {len(paths)} train shards")

    bg = np.zeros(V * V, dtype=np.int64)
    ug = np.zeros(V, dtype=np.int64)
    t0 = time.time()
    for i, p in enumerate(paths):
        t = load_shard(p).astype(np.int64)
        ug += np.bincount(t, minlength=V).astype(np.int64)
        # bigram code = prev * V + next
        bg += np.bincount(t[:-1] * V + t[1:], minlength=V * V).astype(np.int64)
        print(f"  shard {i}: tokens={len(t):,}  elapsed={time.time()-t0:.1f}s")

    bg = bg.reshape(V, V)
    prev_total = bg.sum(axis=1)            # (V,)
    unigram = ug / ug.sum()                # (V,)
    log_unigram = np.log(np.maximum(unigram, 1e-12)).astype(np.float32)

    # Smoothed conditional: (count + alpha * unigram) / (prev_total + alpha)
    # alpha=1.0 if prev was seen >=100 times; else alpha=100 (back off harder).
    alpha = np.where(prev_total >= 100, 1.0, 100.0).astype(np.float64)
    smoothed = (bg + alpha[:, None] * unigram[None, :]) / (prev_total[:, None] + alpha[:, None])
    log_bigram = np.log(np.maximum(smoothed, 1e-12)).astype(np.float32)

    np.save(args.out, log_bigram)
    np.save(args.unigram_out, log_unigram)
    print(f"wrote {args.out}  shape={log_bigram.shape}  dtype={log_bigram.dtype}  size={log_bigram.nbytes/1e6:.2f} MB")
    print(f"wrote {args.unigram_out}")

    # Quick sanity: empirical val_loss floor under bigram-only.
    val_paths = shard_paths("val")
    if val_paths:
        v = load_shard(val_paths[0]).astype(np.int64)
        # avg -log p(v[t] | v[t-1])
        nll = -log_bigram[v[:-1], v[1:]].mean()
        print(f"bigram-only val NLL = {nll:.4f} nats/tok = {nll/np.log(2):.4f} bits/tok")


if __name__ == "__main__":
    main()
