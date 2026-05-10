"""Expanded analysis over multiple train shards.

Adds: cross-shard stability of statistics (does shard 0 generalize?),
larger bigram inventory (no subsampling), trigram top-N, doc-length
distribution computed on the train side, rare-token tail behavior.
"""
import os, glob, math, collections, time
import numpy as np
import sentencepiece as spm

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DS = os.path.join(ROOT, "datasets", "fineweb10B_sp1024")
TOK = os.path.join(ROOT, "tokenizers", "fineweb_1024_bpe.model")

sp = spm.SentencePieceProcessor(model_file=TOK)
V = sp.vocab_size()

def piece_bytes(i):
    p = sp.id_to_piece(i)
    if sp.is_control(i) or sp.is_unknown(i):
        return 0
    return len(p.replace("▁", " ").encode("utf-8"))
byte_len = np.array([piece_bytes(i) for i in range(V)], dtype=np.int32)

def load_shard(path):
    with open(path, "rb") as f:
        hdr = np.fromfile(f, dtype="<i4", count=256)
        n = int(hdr[2])
        toks = np.fromfile(f, dtype="<u2", count=n, offset=0)
    return toks

train_files = sorted(glob.glob(os.path.join(DS, "fineweb_train_*.bin")))
val_files = sorted(glob.glob(os.path.join(DS, "fineweb_val_*.bin")))
print(f"shards: train={len(train_files)} val={len(val_files)}")

# ---- per-shard stability ----
print("\n=== per-shard unigram drift (sanity: should be ~flat) ===")
print(f"{'shard':>6} {'tokens':>12} {'bytes/tok':>10} {'H_bits':>8} {'top32%':>7} {'unused':>7}")
shard_counts = []
for i, f in enumerate(train_files):
    t = load_shard(f)
    c = np.bincount(t, minlength=V).astype(np.int64)
    shard_counts.append(c)
    p = c[c>0] / c.sum()
    H = -(p*np.log2(p)).sum()
    bpt = byte_len[t].mean()
    order = np.argsort(-c)
    top32 = c[order[:32]].sum()/c.sum()
    unused = int((c==0).sum())
    print(f"{i:>6} {len(t):>12,} {bpt:>10.4f} {H:>8.4f} {top32:>7.3f} {unused:>7}")

agg = sum(shard_counts)
print(f"\naggregated train: {int(agg.sum()):,} tokens")
p = agg[agg>0] / agg.sum()
H_train = -(p*np.log2(p)).sum()
mean_bpt = (byte_len * agg).sum() / agg.sum()
print(f"aggregated bytes/token = {mean_bpt:.4f}, H = {H_train:.4f}, H/byte = {H_train/mean_bpt:.4f}")

# rank stability: same top-128 across shards?
top128 = [set(np.argsort(-c)[:128].tolist()) for c in shard_counts]
inter = top128[0].copy()
for s in top128[1:]:
    inter &= s
print(f"top-128 ids common to all shards: {len(inter)}/128")

# ---- bigram (full, no subsampling) on first 4 shards ----
print("\n=== full bigram inventory (4 shards = 400M tokens) ===")
t0 = time.time()
big_counter = np.zeros(V*V, dtype=np.int64)
for f in train_files[:4]:
    t = load_shard(f).astype(np.int64)
    bg = (t[:-1] * V) + t[1:]
    big_counter += np.bincount(bg, minlength=V*V).astype(np.int64)
print(f"counted in {time.time()-t0:.1f}s")
total_bg = big_counter.sum()
nonzero = (big_counter > 0).sum()
print(f"distinct bigrams seen: {int(nonzero):,} / {V*V:,} possible ({100*nonzero/(V*V):.1f}%)")
top_idx = np.argsort(-big_counter)[:5000]
top10 = top_idx[:10]
top1k_mass = big_counter[top_idx[:1000]].sum() / total_bg
top5k_mass = big_counter[top_idx[:5000]].sum() / total_bg
top100_mass = big_counter[top_idx[:100]].sum() / total_bg
print(f"bigram mass — top-100: {top100_mass:.3f}  top-1k: {top1k_mass:.3f}  top-5k: {top5k_mass:.3f}")

# bigram entropy (on a per-prev-token conditional, weighted average) —
# the real "n-gram prior baseline"
# H(next | prev) = sum_prev p(prev) H(next | prev)
print("computing conditional entropy H(next|prev)...")
bg_mat = big_counter.reshape(V, V).astype(np.float64)
prev_counts = bg_mat.sum(axis=1)
mask = prev_counts > 0
cond_p = np.zeros_like(bg_mat)
cond_p[mask] = bg_mat[mask] / prev_counts[mask, None]
with np.errstate(divide='ignore', invalid='ignore'):
    H_cond_per_prev = -np.where(cond_p>0, cond_p*np.log2(cond_p), 0.0).sum(axis=1)
H_bigram = (prev_counts/prev_counts.sum() * H_cond_per_prev).sum()
print(f"H(next|prev) = {H_bigram:.4f} bits/token")
print(f"   vs unigram H = {H_train:.4f}, gain from bigram = {H_train-H_bigram:.4f} bits/tok")
print(f"   per-byte:    H_bigram/bytes = {H_bigram/mean_bpt:.4f}  (still upper-bounds what an in-model bigram prior alone could reach)")

# ---- val doc-length, redone for completeness with train comparison ----
val = load_shard(val_files[0])
bos_pos_val = np.where(val == 1)[0]
val_lengths = np.diff(np.append(bos_pos_val, len(val)))
print("\n=== doc length (tokens) ===")
print(f"VAL  n={len(val_lengths):,}  mean={val_lengths.mean():.0f}  median={np.median(val_lengths):.0f}  p50/p90/p95/p99={np.percentile(val_lengths,[50,90,95,99]).astype(int)}")
# train doc lengths from first 4 shards
trd = []
for f in train_files[:4]:
    t = load_shard(f)
    pos = np.where(t == 1)[0]
    if len(pos) > 1:
        trd.append(np.diff(pos))
trd = np.concatenate(trd)
print(f"TRAIN n={len(trd):,}  mean={trd.mean():.0f}  median={np.median(trd):.0f}  p50/p90/p95/p99={np.percentile(trd,[50,90,95,99]).astype(int)}")

# ---- in-window repeat rate at multiple windows ----
print("\n=== bigram repeat rate by window (val) ===")
for win in [256, 512, 1024, 2048, 4096]:
    seen = total = 0
    for i in range(0, min(len(val)-win, 4_000_000), win):
        ch = val[i:i+win].astype(np.int64)
        bg = (ch[:-1]*V) + ch[1:]
        u = len(np.unique(bg))
        seen += len(bg) - u
        total += len(bg)
    print(f"  win={win:>5}: repeat-rate = {seen/total:.3f}")

# ---- token-level repeat rate (unigram, more relevant for retrieval-style) ----
print("\n=== unigram in-window novelty (val) ===")
for win in [512, 2048]:
    seen_pct = []
    for i in range(0, min(len(val)-win, 1_000_000), win):
        ch = val[i:i+win]
        seen_pct.append(len(np.unique(ch))/len(ch))
    print(f"  win={win}: distinct/total = {np.mean(seen_pct):.3f}")

# ---- artifact budget for an n-gram table ----
print("\n=== n-gram artifact budget ===")
# bigram rank list at int4 + sorted-by-prev row index
for K in [1000, 2000, 5000, 10000]:
    cells = K
    bytes_int4 = (cells // 2)
    print(f"  top-{K} bigrams: ~{bytes_int4:,} bytes int4 ids + {2*K} bytes scales")
