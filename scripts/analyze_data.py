"""Quick exploratory analysis of the FineWeb sp1024 train shard + val.

Goal: surface features the SOTA stack can exploit. Reports on
- bytes/token (the BPB scoring substrate)
- token frequency distribution (Zipf, head/tail mass)
- doc length distribution (relevant for TTT phase boundaries)
- bigram concentration (n-gram-prior delta)
- case / whitespace structure (CaseOps headroom)
- BOS/doc-boundary frequency (SmearGate BOS-fix premise)
- repetition rates within docs (TTT exploitable copy)
"""
import os, sys, glob, math, collections
import numpy as np
import sentencepiece as spm

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DS = os.path.join(ROOT, "datasets", "fineweb10B_sp1024")
TOK = os.path.join(ROOT, "tokenizers", "fineweb_1024_bpe.model")

sp = spm.SentencePieceProcessor(model_file=TOK)
V = sp.vocab_size()
print(f"vocab_size = {V}")

# byte-length per token id
def piece_bytes(i):
    p = sp.id_to_piece(i)
    # SentencePiece uses U+2581 as space prefix
    s = p.replace("▁", " ")
    # control / unknown tokens have 0 bytes
    if sp.is_control(i) or sp.is_unknown(i):
        return 0
    return len(s.encode("utf-8"))

byte_len = np.array([piece_bytes(i) for i in range(V)], dtype=np.int32)
has_space = np.array([sp.id_to_piece(i).startswith("▁") for i in range(V)], dtype=np.bool_)
print(f"avg bytes/piece = {byte_len.mean():.3f}  median = {np.median(byte_len):.1f}  max = {byte_len.max()}")
print(f"pieces with leading space prefix: {has_space.sum()} / {V}")

def load_shard(path):
    with open(path, "rb") as f:
        hdr = np.fromfile(f, dtype="<i4", count=256)
        n = int(hdr[2])
        toks = np.fromfile(f, dtype="<u2", count=n, offset=0)
    return toks

train_files = sorted(glob.glob(os.path.join(DS, "fineweb_train_*.bin")))
val_files = sorted(glob.glob(os.path.join(DS, "fineweb_val_*.bin")))
print(f"train shards: {len(train_files)}  val shards: {len(val_files)}")

train = load_shard(train_files[0])
val = load_shard(val_files[0])
print(f"train tokens (1 shard): {len(train):,}    val tokens: {len(val):,}")

def report(name, toks):
    print(f"\n=== {name}: {len(toks):,} tokens ===")
    # bytes-per-token (matters for BPB)
    bpt = byte_len[toks].mean()
    print(f"avg bytes/token = {bpt:.4f}  -> token/byte ratio = {1/bpt:.4f}")
    # token frequency
    counts = np.bincount(toks, minlength=V).astype(np.int64)
    nz = counts[counts > 0]
    p = nz / nz.sum()
    H = -(p * np.log2(p)).sum()
    print(f"token entropy = {H:.4f} bits/token  (vocab uniform max = {math.log2(V):.4f})")
    print(f"H per byte    = {H/bpt:.4f} bits/byte (info-theoretic floor on this tokenization)")
    # head mass
    order = np.argsort(-counts)
    top = order[:32]
    head_mass = counts[top].sum() / counts.sum()
    top128_mass = counts[order[:128]].sum() / counts.sum()
    top512_mass = counts[order[:512]].sum() / counts.sum()
    print(f"top-32 mass = {head_mass:.3f}   top-128 = {top128_mass:.3f}   top-512 = {top512_mass:.3f}")
    print("top 20 tokens (id, count, piece):")
    for i in top[:20]:
        piece = sp.id_to_piece(int(i)).replace("▁", "_")
        print(f"  {int(i):4d}  {int(counts[i]):>10d}  {piece!r}")
    # rare-tail
    rare = (counts == 0).sum()
    print(f"unused ids: {rare}/{V}")
    # bigram concentration
    big = (toks[:-1].astype(np.int64) * V) + toks[1:].astype(np.int64)
    bc = collections.Counter()
    # sample to keep memory in check
    step = max(1, len(big)//5_000_000)
    bc.update(big[::step].tolist())
    most = bc.most_common(5)
    total_bg = sum(bc.values())
    top10_bg_mass = sum(c for _, c in bc.most_common(10)) / total_bg
    top1k_bg_mass = sum(c for _, c in bc.most_common(1000)) / total_bg
    print(f"bigram top-10 mass = {top10_bg_mass:.3f}   top-1000 = {top1k_bg_mass:.3f}   distinct (sampled) = {len(bc):,}")
    print("top 5 bigrams:")
    for code, c in most:
        a, b = divmod(code, V)
        pa = sp.id_to_piece(int(a)).replace("▁", "_")
        pb = sp.id_to_piece(int(b)).replace("▁", "_")
        print(f"  ({pa!r},{pb!r}) x{c}")
    # repetition: pct of bigrams whose pair appeared earlier in the same window
    win = 2048
    seen_local_repeats = 0; total = 0
    for i in range(0, min(len(toks)-win, 200_000), win):
        chunk = toks[i:i+win]
        bg = (chunk[:-1].astype(np.int64) * V) + chunk[1:].astype(np.int64)
        u, idx = np.unique(bg, return_inverse=True)
        # repeats = total - distinct
        seen_local_repeats += len(bg) - len(u)
        total += len(bg)
    print(f"in-window bigram repeat rate (win={win}) = {seen_local_repeats/max(total,1):.3f}")

report("VAL", val)
report("TRAIN[shard 0]", train)

# special-token / doc-boundary detection
# By sentencepiece convention id 0..3 are <unk>,<s>,</s>,<pad>; FineWeb shards typically use 0 as BOS marker.
print("\n=== special token positions in val ===")
for sid in range(4):
    cnt = int((val == sid).sum())
    print(f"  id {sid} ({sp.id_to_piece(sid)!r}): {cnt}")
# distance between BOS-like markers
for sid in [0, 1, 2]:
    pos = np.where(val == sid)[0]
    if len(pos) > 1:
        gaps = np.diff(pos)
        print(f"  doc-boundary candidate id={sid}: count={len(pos)}, mean gap={gaps.mean():.0f}, median={np.median(gaps):.0f}, p95={np.percentile(gaps,95):.0f}")
