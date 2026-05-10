"""POC trainer / evaluator for the parameter-golf suite.

POC modes (env POC=...):
  baseline                 plain CE
  bigram_residual          train against (logits + log_bigram[prev]) vs target
  bigram_residual_wrong    same but with row-permuted bigram (control)
  bigram_residual_gated    learnable scalar beta on the prior
  unigram_residual         logits + log_unigram (no prev conditioning)
  trigram_residual         sparse top-K trigram log-prob added (needs trigram artifact)
  token_reweight           down-weight CE on top-K most frequent ids
  lookahead                CE on t+1 + aux CE on t+2 with weight 0.1

Common env flags:
  STEPS=400 SEQ_LEN=1024 BATCH_TOKENS=8192 SEED=42 LR=3e-3 MODEL_DIM=384 LAYERS=6
  TRAIN_SHARDS=2 EVAL_BATCHES=64 TAG=<override>
  EVAL_CACHE=1                enable in-context bigram cache at eval
  EVAL_CACHE_ALPHA=0.3        cache blend weight
  CACHE_WINDOW=0              0=full chunk, K>0=only last K tokens (sliding)
  REWEIGHT_TOPK=32 REWEIGHT_VAL=0.5
  LOOKAHEAD_AUX=0.1           aux loss weight (lookahead mode)
  LOAD_CKPT=path  SAVE_CKPT=path
  SKIP_TRAIN=1                eval-only on a loaded checkpoint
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
RES.mkdir(parents=True, exist_ok=True)
CKPTS.mkdir(parents=True, exist_ok=True)

POC = os.environ.get("POC", "baseline")
SEED = int(os.environ.get("SEED", 42))
STEPS = int(os.environ.get("STEPS", 400))
SEQ_LEN = int(os.environ.get("SEQ_LEN", 1024))
BATCH_TOKENS = int(os.environ.get("BATCH_TOKENS", 8192))
LR = float(os.environ.get("LR", 3e-3))
MODEL_DIM = int(os.environ.get("MODEL_DIM", 384))
LAYERS = int(os.environ.get("LAYERS", 6))
HEADS = int(os.environ.get("HEADS", 6))
TRAIN_SHARDS = int(os.environ.get("TRAIN_SHARDS", 2))
EVAL_BATCHES = int(os.environ.get("EVAL_BATCHES", 64))
TAG = os.environ.get("TAG", POC)
EVAL_CACHE = bool(int(os.environ.get("EVAL_CACHE", 0)))
EVAL_CACHE_ALPHA = float(os.environ.get("EVAL_CACHE_ALPHA", 0.3))
CACHE_WINDOW = int(os.environ.get("CACHE_WINDOW", 0))  # 0 = full chunk
REWEIGHT_TOPK = int(os.environ.get("REWEIGHT_TOPK", 32))
REWEIGHT_VAL = float(os.environ.get("REWEIGHT_VAL", 0.5))
LOOKAHEAD_AUX = float(os.environ.get("LOOKAHEAD_AUX", 0.1))
LOAD_CKPT = os.environ.get("LOAD_CKPT", "")
SAVE_CKPT = os.environ.get("SAVE_CKPT", "")
SKIP_TRAIN = bool(int(os.environ.get("SKIP_TRAIN", 0)))
WRONG_PERM_SEED = int(os.environ.get("WRONG_PERM_SEED", 12345))

mx.random.seed(SEED)
np.random.seed(SEED)


# ---------------- model ----------------
class MLP(nn.Module):
    def __init__(self, dim, mult=2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * mult, bias=False)
        self.fc2 = nn.Linear(dim * mult, dim, bias=False)

    def __call__(self, x):
        return self.fc2(nn.relu(self.fc1(x)) ** 2)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.ln2 = nn.RMSNorm(dim)
        self.mlp = MLP(dim)
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads

    def __call__(self, x, mask):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.proj(attn)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """Tied-embedding GPT. Optional `gate_beta` scalar (for bigram_residual_gated)
    and optional `aux_head` for lookahead t+2 prediction."""

    def __init__(self, vocab, layers, dim, heads, with_gate=False, with_aux_head=False):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = [Block(dim, heads) for _ in range(layers)]
        self.ln_f = nn.RMSNorm(dim)
        self.dim = dim
        if with_gate:
            self.gate_beta = mx.ones((1,))
        if with_aux_head:
            self.aux_proj = nn.Linear(dim, vocab, bias=False)

    def trunk(self, x):
        h = self.tok_emb(x)
        mask = "causal"
        for b in self.blocks:
            h = b(h, mask)
        return self.ln_f(h)

    def __call__(self, x):
        h = self.trunk(x)
        return h @ self.tok_emb.weight.T

    def aux_logits(self, x):
        h = self.trunk(x)
        return self.aux_proj(h)


# ---------------- data ----------------
def make_loader(split, shards):
    paths = shard_paths(split)
    if shards is not None:
        paths = paths[:shards]
    arrays = [load_shard(p) for p in paths]
    big = np.concatenate(arrays).astype(np.int32)
    return big


def sample_batch(stream: np.ndarray, batch_tokens: int, seq_len: int, rng,
                 lookahead=False):
    """Returns (x, y) of shape (B, T) plus optionally y2 of shape (B, T)
    for the t+2 lookahead target. Lookahead requires seq_len+2 token slice."""
    extra = 2 if lookahead else 1
    n_seqs = batch_tokens // seq_len
    starts = rng.integers(0, len(stream) - seq_len - extra - 1, size=n_seqs)
    out = np.stack([stream[s : s + seq_len + extra] for s in starts]).astype(np.int32)
    x = out[:, :seq_len]
    y = out[:, 1 : seq_len + 1]
    if lookahead:
        y2 = out[:, 2 : seq_len + 2]
        return x, y, y2
    return x, y, None


# ---------------- priors ----------------
def load_bigram_log_prob():
    p = ART / "bigram_log_prob.npy"
    if not p.exists():
        sys.exit(f"missing {p}; run pocs/build_bigram.py first")
    return np.load(p)


def load_unigram_log_prob():
    p = ART / "unigram_log_prob.npy"
    if not p.exists():
        sys.exit(f"missing {p}; run pocs/build_bigram.py first")
    return np.load(p)


def load_trigram_table():
    """Returns (hash_table, log_prob, table_size) for sparse trigram lookup.

    hash_table[bucket] = (prev1, prev2) packed as uint32 (prev1<<16 | prev2)
                          0xFFFFFFFF means empty.
    log_prob[bucket]  = float32 [V] backoff distribution conditional on (prev1,prev2)
    """
    p = ART / "trigram_table.npz"
    if not p.exists():
        sys.exit(f"missing {p}; run pocs/build_trigram.py first")
    data = np.load(p)
    return data["keys"], data["log_prob"], int(data["table_size"])


def permute_bigram_rows(log_bigram_np, seed):
    """Row-permutation control: prev row k now holds some other prev row's distribution."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(log_bigram_np.shape[0])
    return log_bigram_np[perm]


# ---------------- losses ----------------
def loss_baseline(logits, targets):
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def loss_residual(logits, targets, bias):
    """Generic: CE over (logits + bias). bias shape must broadcast to logits."""
    return nn.losses.cross_entropy(logits + bias, targets, reduction="mean")


def loss_token_reweight(logits, targets, weights):
    per = nn.losses.cross_entropy(logits, targets, reduction="none")
    w = weights[targets]
    return (per * w).sum() / w.sum()


# ---------------- eval ----------------
def eval_val(model, val_stream, batch_size=4, seq_len=None, batches=64,
             logit_bias_fn=None, use_cache=False, cache_alpha=0.3, cache_window=0):
    """Compute mean NLL on val. Returns nats/tok and bits/byte.

    logit_bias_fn(x_mlx) -> tensor broadcastable to logits (or None).
        Used to inject a frozen prior at eval (bigram_residual variants, unigram, trigram).
    use_cache: streaming in-chunk bigram counter blended with `cache_alpha`. If
        cache_window>0, the counter only retains the last `cache_window` bigrams.
    """
    seq_len = seq_len or SEQ_LEN
    byte_len, has_space, is_boundary = piece_byte_lengths()
    byte_len = mx.array(byte_len.astype(np.int32))
    has_space = mx.array(has_space.astype(np.bool_))
    is_boundary = mx.array(is_boundary.astype(np.bool_))

    rng = np.random.default_rng(0)
    tot_nll = 0.0
    tot_tok = 0
    tot_bytes = 0.0
    V = VOCAB_SIZE

    for _ in range(batches):
        need = batch_size * (seq_len + 1)
        s = int(rng.integers(0, len(val_stream) - need))
        chunk = val_stream[s : s + need]
        if len(chunk) < need:
            continue
        ids = chunk.astype(np.int32).reshape(batch_size, seq_len + 1)
        x = mx.array(ids[:, :-1])
        y = mx.array(ids[:, 1:])
        logits = model(x).astype(mx.float32)

        if logit_bias_fn is not None:
            logits = logits + logit_bias_fn(x)

        if use_cache:
            B, T = ids[:, :-1].shape
            log_np = np.zeros((B, T, V), dtype=np.float32)
            ids_np = ids[:, :-1]
            for b in range(B):
                running = np.zeros((V, V), dtype=np.float32)
                if cache_window > 0:
                    history = []  # list of (prev_id, next_id) for sliding window
                for t in range(1, T):
                    p_now = int(ids_np[b, t])
                    row = running[p_now]
                    s_row = row.sum()
                    if s_row > 0:
                        log_np[b, t] = np.log((row + 1e-3) / (s_row + 1e-3 * V))
                    pr = int(ids_np[b, t - 1])
                    running[pr, p_now] += 1.0
                    if cache_window > 0:
                        history.append((pr, p_now))
                        if len(history) > cache_window:
                            evicted = history.pop(0)
                            running[evicted[0], evicted[1]] -= 1.0
            logits = logits + cache_alpha * mx.array(log_np)

        nll = nn.losses.cross_entropy(logits, y, reduction="none")
        tgt_bytes = byte_len[y].astype(mx.float32)
        prev = x
        space_byte = (has_space[y] & ~is_boundary[prev]).astype(mx.float32)
        tgt_bytes = tgt_bytes + space_byte
        tot_nll += float(nll.sum())
        tot_tok += int(y.size)
        tot_bytes += float(tgt_bytes.sum())

    nats_per_tok = tot_nll / max(tot_tok, 1)
    bits_per_byte = (tot_nll / math.log(2)) / max(tot_bytes, 1)
    return nats_per_tok, bits_per_byte, tot_tok, tot_bytes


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


# ---------------- training driver ----------------
def main():
    print(f"[{TAG}] POC={POC} seed={SEED} steps={STEPS} dim={MODEL_DIM} layers={LAYERS} "
          f"seq={SEQ_LEN} batch_tok={BATCH_TOKENS} lr={LR} skip_train={SKIP_TRAIN}")

    train_stream = make_loader("train", TRAIN_SHARDS) if not SKIP_TRAIN else None
    val_stream = make_loader("val", None)
    if train_stream is not None:
        print(f"  train={len(train_stream):,} tokens", end="  ")
    print(f"val={len(val_stream):,} tokens")

    # --- priors ---
    log_bigram_np = None
    log_unigram_np = None
    bigram_bias_logits = None  # MLX array, used in train + eval

    needs_bigram = POC in ("bigram_residual", "bigram_residual_wrong",
                           "bigram_residual_gated") or EVAL_CACHE
    needs_unigram = POC == "unigram_residual"
    needs_trigram = POC == "trigram_residual"

    if needs_bigram:
        log_bigram_np = load_bigram_log_prob()
        if POC == "bigram_residual_wrong":
            log_bigram_np = permute_bigram_rows(log_bigram_np, WRONG_PERM_SEED)
            print(f"  using ROW-PERMUTED bigram (control) seed={WRONG_PERM_SEED}")
        bigram_bias_logits = mx.array(log_bigram_np)

    unigram_bias_logits = None
    if needs_unigram:
        log_unigram_np = load_unigram_log_prob()
        unigram_bias_logits = mx.array(log_unigram_np)  # (V,)

    trigram_keys = trigram_logp = trigram_size = None
    if needs_trigram:
        trigram_keys, trigram_logp, trigram_size = load_trigram_table()
        trigram_keys_mx = mx.array(trigram_keys.astype(np.int64))
        trigram_logp_mx = mx.array(trigram_logp)

    # --- token reweight ---
    weights = None
    if POC == "token_reweight":
        sample = train_stream[: min(len(train_stream), 50_000_000)]
        cnts = np.bincount(sample, minlength=VOCAB_SIZE).astype(np.int64)
        order = np.argsort(-cnts)
        top = order[:REWEIGHT_TOPK]
        w = np.ones(VOCAB_SIZE, dtype=np.float32)
        w[top] = REWEIGHT_VAL
        weights = mx.array(w)
        print(f"  reweighting top-{REWEIGHT_TOPK} ids to {REWEIGHT_VAL}")

    # --- model ---
    with_gate = (POC == "bigram_residual_gated")
    with_aux = (POC == "lookahead")
    model = GPT(VOCAB_SIZE, LAYERS, MODEL_DIM, HEADS,
                with_gate=with_gate, with_aux_head=with_aux)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"  params: {n_params/1e6:.2f} M")

    if LOAD_CKPT:
        load_ckpt(model, LOAD_CKPT)

    opt = optim.AdamW(learning_rate=LR, betas=(0.9, 0.95), weight_decay=0.01)

    # --- bias function applied at train + eval consistently ---
    def make_bias(x):
        # x: (B, T) int. Returns (B, T, V) float bias, or None.
        if POC in ("bigram_residual", "bigram_residual_wrong"):
            return bigram_bias_logits[x]
        if POC == "bigram_residual_gated":
            return model.gate_beta * bigram_bias_logits[x]
        if POC == "unigram_residual":
            # broadcast (V,) to (B, T, V)
            return unigram_bias_logits[None, None, :]
        if POC == "trigram_residual":
            # not supported in MLX scatter cleanly; we approximate by adding
            # bigram + small trigram delta computed on host and shipped over.
            # For training simplicity we ship the bias from a python-side lookup.
            # Implementation note: handled via numpy in compute_trigram_bias.
            B, T = x.shape[0], x.shape[1]
            xn = np.asarray(x)
            bias = compute_trigram_bias_np(xn, trigram_keys, trigram_logp, trigram_size)
            return mx.array(bias)
        return None

    # closure for compute_trigram_bias_np
    def compute_trigram_bias_np_inner(x_np):
        return compute_trigram_bias_np(x_np, trigram_keys, trigram_logp, trigram_size)

    def loss_fn(model_, x, y, y2_or_none):
        logits = model_(x).astype(mx.float32)
        bias = make_bias(x)
        if bias is not None:
            logits = logits + bias
        if POC == "token_reweight":
            return loss_token_reweight(logits, y, weights)
        if POC == "lookahead":
            primary = nn.losses.cross_entropy(logits, y, reduction="mean")
            aux_logits = model_.aux_logits(x).astype(mx.float32)
            aux = nn.losses.cross_entropy(aux_logits, y2_or_none, reduction="mean")
            return primary + LOOKAHEAD_AUX * aux
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    rng = np.random.default_rng(SEED)
    losses = []
    t0 = time.time()

    if not SKIP_TRAIN:
        for step in range(1, STEPS + 1):
            x_np, y_np, y2_np = sample_batch(
                train_stream, BATCH_TOKENS, SEQ_LEN, rng,
                lookahead=(POC == "lookahead"),
            )
            x = mx.array(x_np)
            y = mx.array(y_np)
            y2 = mx.array(y2_np) if y2_np is not None else None
            loss, grads = loss_and_grad(model, x, y, y2)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)
            losses.append(float(loss))
            if step % 25 == 0 or step == 1:
                print(f"  step {step:>4}  loss={float(loss):.4f}  "
                      f"elapsed={time.time()-t0:.1f}s")
        elapsed = time.time() - t0
        print(f"[{TAG}] training done in {elapsed:.1f}s")
        if SAVE_CKPT:
            save_ckpt(model, SAVE_CKPT)
    else:
        elapsed = 0.0
        print(f"[{TAG}] SKIP_TRAIN=1; eval-only")

    # --- eval ---
    eval_bias_fn = None
    if POC in ("bigram_residual", "bigram_residual_wrong",
               "bigram_residual_gated", "unigram_residual"):
        eval_bias_fn = make_bias
    elif POC == "trigram_residual":
        eval_bias_fn = make_bias

    nats, bpb, ntok, nbytes = eval_val(
        model, val_stream,
        batch_size=4, seq_len=SEQ_LEN, batches=EVAL_BATCHES,
        logit_bias_fn=eval_bias_fn,
        use_cache=EVAL_CACHE, cache_alpha=EVAL_CACHE_ALPHA,
        cache_window=CACHE_WINDOW,
    )
    print(f"[{TAG}] val nats/tok = {nats:.4f}   val bpb = {bpb:.4f}   "
          f"tok={ntok:,} bytes={nbytes:,.0f}")

    out = {
        "tag": TAG, "poc": POC, "seed": SEED, "steps": STEPS,
        "seq_len": SEQ_LEN, "batch_tokens": BATCH_TOKENS, "lr": LR,
        "model_dim": MODEL_DIM, "layers": LAYERS, "heads": HEADS,
        "train_shards": TRAIN_SHARDS, "elapsed_sec": elapsed,
        "final_train_loss": float(np.mean(losses[-10:])) if losses else None,
        "val_nats_per_tok": nats, "val_bpb": bpb,
        "eval_cache": EVAL_CACHE, "eval_cache_alpha": EVAL_CACHE_ALPHA,
        "cache_window": CACHE_WINDOW, "skip_train": SKIP_TRAIN,
        "params_million": n_params / 1e6,
        "lookahead_aux": LOOKAHEAD_AUX if POC == "lookahead" else None,
    }
    out_path = RES / f"{TAG}.seed{SEED}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[{TAG}] wrote {out_path}")


def compute_trigram_bias_np(x_np, keys, log_prob, table_size, max_probe=8):
    """Vectorized sparse trigram lookup.
    x_np: (B, T) int. Returns (B, T, V) where positions <2 are zero.
    For each position t>=2 we look up (x[t-1], x[t]) -> log_prob row.
    """
    B, T = x_np.shape
    V = log_prob.shape[1]
    bias = np.zeros((B, T, V), dtype=np.float32)
    if T < 3:
        return bias
    # query keys for positions 2..T-1: ctx = (x[t-1], x[t])
    p1 = x_np[:, 1:-1].astype(np.uint32)  # (B, T-2)
    p2 = x_np[:, 2:].astype(np.uint32)    # (B, T-2)
    q = (p1 << 16) | p2                   # (B, T-2)
    h0 = (q.astype(np.uint64) * 2654435761) & (np.uint64(table_size - 1))
    # build (B, T-2) chosen slot via short linear probe
    chosen = np.full(q.shape, -1, dtype=np.int64)  # -1 = not found
    h = h0.copy()
    for _ in range(max_probe):
        cand_keys = keys[h]
        match = (cand_keys == q) & (chosen == -1)
        empty = (cand_keys == np.uint32(0xFFFFFFFF)) & (chosen == -1)
        chosen = np.where(match, h.astype(np.int64), chosen)
        # stop probing this slot if matched OR found empty (terminate chain)
        # mark empty as -2 sentinel so we don't continue probing
        chosen = np.where(empty, -2, chosen)
        h = (h + 1) & np.uint64(table_size - 1)
    found_mask = chosen >= 0
    rows = np.where(found_mask, chosen, 0).astype(np.int64)  # safe index
    looked_up = log_prob[rows]  # (B, T-2, V)
    looked_up = np.where(found_mask[..., None], looked_up, 0.0).astype(np.float32)
    bias[:, 2:T] = looked_up
    return bias


if __name__ == "__main__":
    main()
