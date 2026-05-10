"""Full-scale MLX trainer for 12L x 512d (or larger) runs.

Architectural upgrades over train_mlx.py:
  - GQA (Q heads != KV heads)
  - Partial RoPE (rotate first ROPE_DIMS of each head)
  - LR schedule: linear warmup + linear warmdown to MIN_LR_FRAC * peak
  - Logit softcap (tanh-based, cap=SOFTCAP)
  - Periodic val_bpb every VAL_EVERY steps
  - Checkpoint save/load
  - POC modes: baseline | bigram_residual_gated

Env config:
  VOCAB=1024 LAYERS=12 MODEL_DIM=512 HEADS=8 KV_HEADS=4 MLP_MULT=4
  SEQ_LEN=2048 BATCH_TOKENS=8192 STEPS=5000 LR=3e-3
  WARMUP_STEPS=50 WARMDOWN_FRAC=0.15 MIN_LR_FRAC=0.1
  ROPE_DIMS=16 ROPE_BASE=10000 SOFTCAP=30.0
  TRAIN_SHARDS=16 VAL_EVERY=500 SEED=42
  TAG=run_name SAVE_CKPT=path LOAD_CKPT=path SKIP_TRAIN=0
  POC=baseline | bigram_residual_gated
  EVAL_CACHE=0 EVAL_CACHE_ALPHA=0.3 CACHE_WINDOW=512
  EVAL_BATCHES=128 EVAL_BATCH_SIZE=4
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.data import VOCAB_SIZE, BOS_ID, load_shard, shard_paths, piece_byte_lengths

ART = Path(__file__).resolve().parent / "artifacts"
RES = Path(__file__).resolve().parent / "results"
CKPTS = Path(__file__).resolve().parent / "ckpts"
RES.mkdir(parents=True, exist_ok=True); CKPTS.mkdir(parents=True, exist_ok=True)


def envi(k, d): return int(os.environ.get(k, d))
def envf(k, d): return float(os.environ.get(k, d))
def envs(k, d): return os.environ.get(k, d)
def envb(k, d): return bool(int(os.environ.get(k, d)))

VOCAB = envi("VOCAB", VOCAB_SIZE)
LAYERS = envi("LAYERS", 12)
MODEL_DIM = envi("MODEL_DIM", 512)
HEADS = envi("HEADS", 8)
KV_HEADS = envi("KV_HEADS", 4)
MLP_MULT = envi("MLP_MULT", 4)
SEQ_LEN = envi("SEQ_LEN", 2048)
BATCH_TOKENS = envi("BATCH_TOKENS", 8192)
STEPS = envi("STEPS", 5000)
LR = envf("LR", 3e-3)
WARMUP_STEPS = envi("WARMUP_STEPS", 50)
WARMDOWN_FRAC = envf("WARMDOWN_FRAC", 0.15)
MIN_LR_FRAC = envf("MIN_LR_FRAC", 0.1)
ROPE_DIMS = envi("ROPE_DIMS", 16)
ROPE_BASE = envf("ROPE_BASE", 10000.0)
SOFTCAP = envf("SOFTCAP", 30.0)
TRAIN_SHARDS = envi("TRAIN_SHARDS", 16)
VAL_EVERY = envi("VAL_EVERY", 500)
SEED = envi("SEED", 42)
POC = envs("POC", "baseline")
TAG = envs("TAG", POC)
EVAL_CACHE = envb("EVAL_CACHE", 0)
EVAL_CACHE_ALPHA = envf("EVAL_CACHE_ALPHA", 0.3)
CACHE_WINDOW = envi("CACHE_WINDOW", 512)
EVAL_TRIGRAM = envb("EVAL_TRIGRAM", 0)
EVAL_TRIGRAM_ALPHA = envf("EVAL_TRIGRAM_ALPHA", 0.1)
EVAL_BATCHES = envi("EVAL_BATCHES", 128)
EVAL_BATCH_SIZE = envi("EVAL_BATCH_SIZE", 4)
SAVE_CKPT = envs("SAVE_CKPT", "")
LOAD_CKPT = envs("LOAD_CKPT", "")
SKIP_TRAIN = envb("SKIP_TRAIN", 0)

mx.random.seed(SEED)
np.random.seed(SEED)


# ---------------- RoPE ----------------
def precompute_rope(seq_len, rope_dims, base):
    """Returns (cos, sin) of shape (seq_len, rope_dims/2) for partial RoPE."""
    half = rope_dims // 2
    inv_freq = 1.0 / (base ** (np.arange(0, rope_dims, 2, dtype=np.float32) / rope_dims))
    t = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(t, inv_freq)  # (T, half)
    return mx.array(np.cos(freqs)), mx.array(np.sin(freqs))


def apply_rope(x, cos, sin, rope_dims):
    """Apply RoPE to first `rope_dims` of x. x shape (B, H, T, head_dim)."""
    if rope_dims == 0:
        return x
    x1 = x[..., :rope_dims]
    x2 = x[..., rope_dims:]
    half = rope_dims // 2
    a = x1[..., :half]
    b = x1[..., half:]
    # cos/sin: (T, half) -> broadcast to (1, 1, T, half)
    cos_b = cos[None, None, : x.shape[2], :]
    sin_b = sin[None, None, : x.shape[2], :]
    rotated = mx.concatenate([a * cos_b - b * sin_b, a * sin_b + b * cos_b], axis=-1)
    return mx.concatenate([rotated, x2], axis=-1)


# ---------------- model ----------------
class MLP(nn.Module):
    def __init__(self, dim, mult):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * mult, bias=False)
        self.fc2 = nn.Linear(dim * mult, dim, bias=False)

    def __call__(self, x):
        return self.fc2(nn.relu(self.fc1(x)) ** 2)


class Block(nn.Module):
    def __init__(self, dim, heads, kv_heads, mlp_mult):
        super().__init__()
        assert dim % heads == 0
        assert heads % kv_heads == 0
        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.kv_dim = self.head_dim * kv_heads
        self.ln1 = nn.RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ln2 = nn.RMSNorm(dim)
        self.mlp = MLP(dim, mlp_mult)

    def __call__(self, x, cos, sin, rope_dims):
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).reshape(B, T, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, T, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, T, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = apply_rope(q, cos, sin, rope_dims)
        k = apply_rope(k, cos, sin, rope_dims)
        # repeat K, V to heads count
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = mx.repeat(k, rep, axis=1)
            v = mx.repeat(v, rep, axis=1)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(attn)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab, layers, dim, heads, kv_heads, mlp_mult,
                 max_seq_len, rope_dims, rope_base, softcap, with_gate):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = [Block(dim, heads, kv_heads, mlp_mult) for _ in range(layers)]
        self.ln_f = nn.RMSNorm(dim)
        self.softcap = softcap
        self.rope_dims = rope_dims
        cos, sin = precompute_rope(max_seq_len, rope_dims, rope_base)
        self.rope_cos = cos
        self.rope_sin = sin
        if with_gate:
            self.gate_beta = mx.ones((1,))

    def trunk(self, x):
        h = self.tok_emb(x)
        for b in self.blocks:
            h = b(h, self.rope_cos, self.rope_sin, self.rope_dims)
        return self.ln_f(h)

    def __call__(self, x):
        h = self.trunk(x)
        logits = h @ self.tok_emb.weight.T
        if self.softcap > 0:
            logits = self.softcap * mx.tanh(logits / self.softcap)
        return logits


# ---------------- data ----------------
def make_loader(split, shards):
    paths = shard_paths(split)
    if shards is not None:
        paths = paths[:shards]
    arrays = [load_shard(p) for p in paths]
    return np.concatenate(arrays).astype(np.int32)


def sample_batch(stream, batch_tokens, seq_len, rng):
    n = batch_tokens // seq_len
    starts = rng.integers(0, len(stream) - seq_len - 2, size=n)
    out = np.stack([stream[s : s + seq_len + 1] for s in starts]).astype(np.int32)
    return out[:, :-1], out[:, 1:]


# ---------------- priors ----------------
def load_bigram():
    p = ART / "bigram_log_prob.npy"
    if not p.exists():
        sys.exit(f"missing {p}; run pocs/build_bigram.py first")
    return mx.array(np.load(p))


# ---------------- LR schedule ----------------
def lr_at(step, total):
    """Triangle: linear warmup; flat at peak; linear warmdown to MIN_LR_FRAC*LR."""
    if step <= WARMUP_STEPS:
        return LR * (step / max(1, WARMUP_STEPS))
    warmdown_start = int(total * (1.0 - WARMDOWN_FRAC))
    if step <= warmdown_start:
        return LR
    # warmdown
    frac = (step - warmdown_start) / max(1, total - warmdown_start)
    return LR * (1.0 - (1.0 - MIN_LR_FRAC) * frac)


# ---------------- eval ----------------
def _load_engineered_priors():
    """Lazy: load KN bigram + SB trigram artifacts. Returns (log_kn, tri_keys, tri_counts, tri_size)."""
    log_kn = np.load(ART / "bigram_kn_log_prob.npy")
    tri = np.load(ART / "trigram_sb_dense.npz")
    return log_kn, tri["keys"], tri["counts"], int(tri["table_size"])


def _sb_trigram_bias(x_np, log_kn, tri_keys, tri_counts, tri_size, max_probe=8):
    """Compute SB trigram log-score per position. (B, T) -> (B, T, V).
    For positions <2 or context not found, returns log(0.4) + log_kn[prev_now]."""
    B, T = x_np.shape
    V = log_kn.shape[1]
    # Default: 0.4 * KN_bigram(. | x[t]) — used at unfound contexts and t<2.
    log_back = np.log(0.4) + log_kn[x_np]   # (B, T, V)
    out = log_back.copy()
    if T < 3:
        return out
    p1 = x_np[:, 1:-1].astype(np.uint32)
    p2 = x_np[:, 2:].astype(np.uint32)
    q = (p1 << 16) | p2
    h = (q.astype(np.uint64) * 2654435761) & np.uint64(tri_size - 1)
    chosen = np.full(q.shape, -1, dtype=np.int64)
    for _ in range(max_probe):
        cand = tri_keys[h]
        match = (cand == q) & (chosen == -1)
        empty = (cand == np.uint32(0xFFFFFFFF)) & (chosen == -1)
        chosen = np.where(match, h.astype(np.int64), chosen)
        chosen = np.where(empty, -2, chosen)
        h = (h + 1) & np.uint64(tri_size - 1)
    found = chosen >= 0
    rows = np.where(found, chosen, 0).astype(np.int64)
    cnt = tri_counts[rows].astype(np.float32)
    cnt_sum = cnt.sum(axis=-1, keepdims=True)
    cnt = cnt + 1e-3
    cnt_sum = cnt_sum + 1e-3 * V
    log_tri = np.log(cnt) - np.log(cnt_sum)            # (B, T-2, V)
    log_back_sub = np.log(0.4) + log_kn[x_np[:, 2:]]    # (B, T-2, V)
    sub = np.where(found[..., None], log_tri, log_back_sub)
    out[:, 2:T] = sub
    return out


def eval_val(model, val_stream, batches, batch_size, seq_len, log_bigram,
             use_residual_bias=False, use_cache=False, cache_alpha=0.3,
             cache_window=0,
             use_trigram=False, trigram_alpha=0.1):
    """Returns (nats_per_tok, val_bpb, tokens, bytes)."""
    byte_len, has_space, is_boundary = piece_byte_lengths()
    byte_len_mx = mx.array(byte_len.astype(np.int32))
    has_space_mx = mx.array(has_space.astype(np.bool_))
    is_boundary_mx = mx.array(is_boundary.astype(np.bool_))
    rng = np.random.default_rng(0)
    tot_nll = 0.0; tot_tok = 0; tot_bytes = 0.0
    V = VOCAB

    log_kn_np = tri_keys = tri_counts = tri_size = None
    if use_trigram:
        log_kn_np, tri_keys, tri_counts, tri_size = _load_engineered_priors()

    for _ in range(batches):
        need = batch_size * (seq_len + 1)
        s = int(rng.integers(0, len(val_stream) - need))
        ids = val_stream[s : s + need].astype(np.int32).reshape(batch_size, seq_len + 1)
        x = mx.array(ids[:, :-1])
        y = mx.array(ids[:, 1:])
        logits = model(x).astype(mx.float32)
        if use_residual_bias:
            beta = float(model.gate_beta.item()) if hasattr(model, "gate_beta") else 1.0
            logits = logits + beta * log_bigram[x]
        if use_trigram:
            tri_bias = _sb_trigram_bias(ids[:, :-1], log_kn_np, tri_keys, tri_counts, tri_size)
            logits = logits + trigram_alpha * mx.array(tri_bias)
        if use_cache:
            B, T = ids[:, :-1].shape
            log_np = np.zeros((B, T, V), dtype=np.float32)
            ids_np = ids[:, :-1]
            for b in range(B):
                running = np.zeros((V, V), dtype=np.float32)
                history = [] if cache_window > 0 else None
                for t in range(1, T):
                    p_now = int(ids_np[b, t])
                    row = running[p_now]
                    s_row = row.sum()
                    if s_row > 0:
                        log_np[b, t] = np.log((row + 1e-3) / (s_row + 1e-3 * V))
                    pr = int(ids_np[b, t - 1])
                    running[pr, p_now] += 1.0
                    if history is not None:
                        history.append((pr, p_now))
                        if len(history) > cache_window:
                            ev = history.pop(0)
                            running[ev[0], ev[1]] -= 1.0
            logits = logits + cache_alpha * mx.array(log_np)
        nll = nn.losses.cross_entropy(logits, y, reduction="none")
        tb = byte_len_mx[y].astype(mx.float32)
        tb = tb + (has_space_mx[y] & ~is_boundary_mx[x]).astype(mx.float32)
        tot_nll += float(nll.sum()); tot_tok += int(y.size); tot_bytes += float(tb.sum())

    return (tot_nll / max(tot_tok, 1),
            (tot_nll / math.log(2)) / max(tot_bytes, 1),
            tot_tok, tot_bytes)


# ---------------- ckpt ----------------
def save_ckpt(model, path):
    flat = dict(tree_flatten(model.parameters()))
    np.savez(path, **{k: np.asarray(v) for k, v in flat.items()})
    print(f"  saved checkpoint -> {path}")


def load_ckpt(model, path):
    data = np.load(path)
    flat = [(k, mx.array(data[k])) for k in data.files]
    model.update(tree_unflatten(flat))
    print(f"  loaded checkpoint <- {path}")


# ---------------- main ----------------
def main():
    print(f"[{TAG}] POC={POC} L={LAYERS} D={MODEL_DIM} H={HEADS}/KV={KV_HEADS} "
          f"MLP={MLP_MULT}x seq={SEQ_LEN} batch_tok={BATCH_TOKENS} steps={STEPS} "
          f"lr={LR} rope_dims={ROPE_DIMS} softcap={SOFTCAP} seed={SEED}")
    print(f"  schedule: warmup={WARMUP_STEPS}  warmdown_frac={WARMDOWN_FRAC}  "
          f"min_lr_frac={MIN_LR_FRAC}")

    train_stream = make_loader("train", TRAIN_SHARDS) if not SKIP_TRAIN else None
    val_stream = make_loader("val", None)
    if train_stream is not None:
        print(f"  train tokens: {len(train_stream):,}", end="  ")
    print(f"val tokens: {len(val_stream):,}")

    log_bigram = None
    if POC == "bigram_residual_gated" or EVAL_CACHE:
        log_bigram = load_bigram()

    with_gate = (POC == "bigram_residual_gated")
    model = GPT(VOCAB, LAYERS, MODEL_DIM, HEADS, KV_HEADS, MLP_MULT,
                max_seq_len=SEQ_LEN, rope_dims=ROPE_DIMS, rope_base=ROPE_BASE,
                softcap=SOFTCAP, with_gate=with_gate)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"  params: {n_params/1e6:.2f} M  fp32 size: {n_params*4/1e6:.1f} MB")

    if LOAD_CKPT:
        load_ckpt(model, LOAD_CKPT)

    opt = optim.AdamW(learning_rate=LR, betas=(0.9, 0.95), weight_decay=0.01)

    def loss_fn(model_, x, y):
        logits = model_(x).astype(mx.float32)
        if POC == "bigram_residual_gated":
            logits = logits + model_.gate_beta * log_bigram[x]
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    rng = np.random.default_rng(SEED)
    losses = []
    val_curve = []
    t0 = time.time()
    last_log_step = 0; last_log_t = t0

    if not SKIP_TRAIN:
        for step in range(1, STEPS + 1):
            cur_lr = lr_at(step, STEPS)
            opt.learning_rate = cur_lr

            x_np, y_np = sample_batch(train_stream, BATCH_TOKENS, SEQ_LEN, rng)
            x = mx.array(x_np); y = mx.array(y_np)
            loss, grads = loss_and_grad(model, x, y)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)
            losses.append(float(loss))

            now = time.time()
            if step == 1 or step % 25 == 0:
                step_dt = (now - last_log_t) / max(1, step - last_log_step)
                eta_s = step_dt * (STEPS - step)
                beta_str = ""
                if with_gate:
                    beta_str = f"  beta={float(model.gate_beta.item()):.3f}"
                print(f"  step {step:>5}/{STEPS}  loss={float(loss):.4f}  "
                      f"lr={cur_lr:.4f}  s/step={step_dt:.2f}  "
                      f"eta={eta_s/60:.1f}m{beta_str}")
                last_log_step = step; last_log_t = now

            if VAL_EVERY > 0 and (step % VAL_EVERY == 0 or step == STEPS):
                t_v = time.time()
                use_resid = (POC == "bigram_residual_gated")
                nats_v, bpb_v, _, _ = eval_val(
                    model, val_stream, batches=16, batch_size=EVAL_BATCH_SIZE,
                    seq_len=SEQ_LEN, log_bigram=log_bigram,
                    use_residual_bias=use_resid, use_cache=False)
                val_curve.append({"step": step, "val_nats": nats_v, "val_bpb": bpb_v})
                print(f"  [val@{step}] nats={nats_v:.4f}  bpb={bpb_v:.4f}  "
                      f"({time.time()-t_v:.1f}s)")

        elapsed = time.time() - t0
        print(f"[{TAG}] training done in {elapsed/60:.1f} min")
        if SAVE_CKPT:
            save_ckpt(model, SAVE_CKPT)
    else:
        elapsed = 0.0
        print(f"[{TAG}] SKIP_TRAIN=1; eval-only")

    # final evals
    use_resid = (POC == "bigram_residual_gated")
    print(f"[{TAG}] final eval (no cache, full val sample)...")
    t_e = time.time()
    nats_a, bpb_a, ntok, nbytes = eval_val(
        model, val_stream, batches=EVAL_BATCHES, batch_size=EVAL_BATCH_SIZE,
        seq_len=SEQ_LEN, log_bigram=log_bigram,
        use_residual_bias=use_resid, use_cache=False,
        use_trigram=EVAL_TRIGRAM, trigram_alpha=EVAL_TRIGRAM_ALPHA)
    print(f"  no_cache    nats/tok={nats_a:.4f}  bpb={bpb_a:.4f}  "
          f"({time.time()-t_e:.1f}s)")

    nats_b = bpb_b = None
    if EVAL_CACHE or POC in ("baseline", "bigram_residual_gated"):
        print(f"[{TAG}] final eval (with cache α={EVAL_CACHE_ALPHA}, win={CACHE_WINDOW})...")
        t_e = time.time()
        nats_b, bpb_b, _, _ = eval_val(
            model, val_stream, batches=EVAL_BATCHES, batch_size=EVAL_BATCH_SIZE,
            seq_len=SEQ_LEN, log_bigram=log_bigram if log_bigram is not None else load_bigram(),
            use_residual_bias=use_resid, use_cache=True,
            cache_alpha=EVAL_CACHE_ALPHA, cache_window=CACHE_WINDOW,
            use_trigram=EVAL_TRIGRAM, trigram_alpha=EVAL_TRIGRAM_ALPHA)
        print(f"  with_cache  nats/tok={nats_b:.4f}  bpb={bpb_b:.4f}  "
              f"({time.time()-t_e:.1f}s)")

    out = {
        "tag": TAG, "poc": POC, "seed": SEED, "steps": STEPS,
        "layers": LAYERS, "model_dim": MODEL_DIM, "heads": HEADS, "kv_heads": KV_HEADS,
        "mlp_mult": MLP_MULT, "seq_len": SEQ_LEN, "batch_tokens": BATCH_TOKENS,
        "lr": LR, "warmup_steps": WARMUP_STEPS, "warmdown_frac": WARMDOWN_FRAC,
        "min_lr_frac": MIN_LR_FRAC, "rope_dims": ROPE_DIMS, "softcap": SOFTCAP,
        "train_shards": TRAIN_SHARDS, "elapsed_sec": elapsed,
        "params_million": n_params / 1e6,
        "final_train_loss": float(np.mean(losses[-25:])) if losses else None,
        "val_nats_per_tok_no_cache": nats_a, "val_bpb_no_cache": bpb_a,
        "val_nats_per_tok_with_cache": nats_b, "val_bpb_with_cache": bpb_b,
        "eval_cache_alpha": EVAL_CACHE_ALPHA, "cache_window": CACHE_WINDOW,
        "val_curve": val_curve,
        "skip_train": SKIP_TRAIN,
    }
    out_path = RES / f"{TAG}.full.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[{TAG}] wrote {out_path}")


if __name__ == "__main__":
    main()
