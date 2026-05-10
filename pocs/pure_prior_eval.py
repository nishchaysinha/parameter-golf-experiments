"""C3: evaluate the static priors directly on val (no neural model).

Reports val_bpb of:
  - unigram only
  - bigram only
  - bigram + in-context cache (eval-time mechanism we used in POCs)

This gives us the absolute floors for each prior, against which the neural
model's contribution can be measured.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.data import VOCAB_SIZE, load_shard, shard_paths, piece_byte_lengths

ART = Path(__file__).resolve().parent / "artifacts"
RES = Path(__file__).resolve().parent / "results"
RES.mkdir(parents=True, exist_ok=True)

V = VOCAB_SIZE


def eval_pure_prior(val, log_prob_fn, batch_size=4, seq_len=1024, batches=64):
    """log_prob_fn(ids[B, T+1]) -> log_prob_for_predictions[B, T, V]."""
    byte_len, has_space, is_boundary = piece_byte_lengths()
    rng = np.random.default_rng(0)
    tot_nll = 0.0
    tot_tok = 0
    tot_bytes = 0.0
    for _ in range(batches):
        need = batch_size * (seq_len + 1)
        s = int(rng.integers(0, len(val) - need))
        ids = val[s : s + need].astype(np.int32).reshape(batch_size, seq_len + 1)
        x = ids[:, :-1]
        y = ids[:, 1:]
        log_probs = log_prob_fn(ids)  # (B, T, V)
        # gather by y
        nll_per_tok = -np.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
        tot_nll += float(nll_per_tok.sum())
        tot_tok += int(y.size)
        # bytes
        tb = byte_len[y].astype(np.float32)
        tb += (has_space[y] & ~is_boundary[x]).astype(np.float32)
        tot_bytes += float(tb.sum())
    nats_per_tok = tot_nll / max(tot_tok, 1)
    bpb = (tot_nll / math.log(2)) / max(tot_bytes, 1)
    return nats_per_tok, bpb, tot_tok, tot_bytes


def main():
    val = np.concatenate([load_shard(p) for p in shard_paths("val")])
    log_unigram = np.load(ART / "unigram_log_prob.npy")  # (V,)
    log_bigram = np.load(ART / "bigram_log_prob.npy")    # (V, V)

    # 1. unigram only
    def fn_uni(ids):
        B, T1 = ids.shape
        T = T1 - 1
        return np.broadcast_to(log_unigram[None, None, :], (B, T, V)).copy()

    nats, bpb, ntok, nbytes = eval_pure_prior(val, fn_uni)
    print(f"[unigram-only]    nats/tok={nats:.4f}  bpb={bpb:.4f}  tok={ntok:,}")
    res_uni = dict(tag="prior_unigram", val_nats_per_tok=nats, val_bpb=bpb,
                   tokens=ntok, bytes=nbytes)

    # 2. bigram only
    def fn_big(ids):
        x = ids[:, :-1]
        return log_bigram[x]

    nats, bpb, ntok, nbytes = eval_pure_prior(val, fn_big)
    print(f"[bigram-only]     nats/tok={nats:.4f}  bpb={bpb:.4f}")
    res_big = dict(tag="prior_bigram", val_nats_per_tok=nats, val_bpb=bpb,
                   tokens=ntok, bytes=nbytes)

    # 3. bigram + in-chunk cache
    def fn_big_cache(ids, alpha=0.3):
        B, T1 = ids.shape
        T = T1 - 1
        log_p = log_bigram[ids[:, :-1]].astype(np.float32)
        ids_np = ids[:, :-1]
        cache = np.zeros((B, T, V), dtype=np.float32)
        for b in range(B):
            running = np.zeros((V, V), dtype=np.float32)
            for t in range(1, T):
                p_now = int(ids_np[b, t])
                row = running[p_now]
                s_row = row.sum()
                if s_row > 0:
                    cache[b, t] = np.log((row + 1e-3) / (s_row + 1e-3 * V))
                pr = int(ids_np[b, t - 1])
                running[pr, p_now] += 1.0
        # blend; renormalize each row to be a proper log-prob
        biased = log_p + alpha * cache
        biased = biased - np.logaddexp.reduce(biased, axis=-1, keepdims=True)
        return biased

    nats, bpb, ntok, nbytes = eval_pure_prior(val, fn_big_cache)
    print(f"[bigram+cache]    nats/tok={nats:.4f}  bpb={bpb:.4f}")
    res_bigc = dict(tag="prior_bigram_cache", val_nats_per_tok=nats, val_bpb=bpb,
                    tokens=ntok, bytes=nbytes)

    out = {"runs": [res_uni, res_big, res_bigc]}
    (RES / "pure_priors.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
