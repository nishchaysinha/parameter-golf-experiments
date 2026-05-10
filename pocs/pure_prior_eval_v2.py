"""Pure-prior eval v2 — adds:
  - KN-smoothed bigram (artifacts/bigram_kn_log_prob.npy)
  - Stupid Backoff trigram with KN bigram fallback (artifacts/trigram_sb_dense.npz)

Compares to the original Laplace bigram for a clean engineered-vs-naive read.
"""
import json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.data import VOCAB_SIZE, load_shard, shard_paths, piece_byte_lengths

ART = Path(__file__).resolve().parent / "artifacts"
RES = Path(__file__).resolve().parent / "results"
RES.mkdir(parents=True, exist_ok=True)
V = VOCAB_SIZE


def eval_pure(val, log_prob_fn, batch_size=4, seq_len=2048, batches=64):
    byte_len, has_space, is_boundary = piece_byte_lengths()
    rng = np.random.default_rng(0)
    tot_nll = 0.0; tot_tok = 0; tot_bytes = 0.0
    for _ in range(batches):
        need = batch_size * (seq_len + 1)
        s = int(rng.integers(0, len(val) - need))
        ids = val[s : s + need].astype(np.int32).reshape(batch_size, seq_len + 1)
        x = ids[:, :-1]; y = ids[:, 1:]
        log_p = log_prob_fn(ids)
        # Need a normalized log-PMF per position. Renormalize defensively
        # in case the score function isn't a proper distribution (e.g. Stupid Backoff).
        log_p = log_p - np.logaddexp.reduce(log_p, axis=-1, keepdims=True)
        nll = -np.take_along_axis(log_p, y[..., None], axis=-1).squeeze(-1)
        tot_nll += float(nll.sum()); tot_tok += int(y.size)
        tb = byte_len[y].astype(np.float32)
        tb += (has_space[y] & ~is_boundary[x]).astype(np.float32)
        tot_bytes += float(tb.sum())
    nats = tot_nll / max(tot_tok, 1)
    bpb = (tot_nll / math.log(2)) / max(tot_bytes, 1)
    return nats, bpb, tot_tok, tot_bytes


def main():
    val = np.concatenate([load_shard(p) for p in shard_paths("val")])

    log_uni = np.load(ART / "unigram_log_prob.npy")
    log_big_laplace = np.load(ART / "bigram_log_prob.npy")
    log_big_kn = np.load(ART / "bigram_kn_log_prob.npy")
    tri = np.load(ART / "trigram_sb_dense.npz")
    tri_keys = tri["keys"]; tri_counts = tri["counts"]
    tri_size = int(tri["table_size"])

    runs = []

    def fn_uni(ids):
        B, T1 = ids.shape; T = T1 - 1
        return np.broadcast_to(log_uni[None, None, :], (B, T, V)).copy()
    n, b, ntok, nbytes = eval_pure(val, fn_uni)
    runs.append({"tag": "v2_unigram", "val_nats": n, "val_bpb": b})
    print(f"[unigram]                       bpb={b:.4f}  nats={n:.4f}")

    def fn_big_laplace(ids):
        return log_big_laplace[ids[:, :-1]]
    n, b, _, _ = eval_pure(val, fn_big_laplace)
    runs.append({"tag": "v2_bigram_laplace", "val_nats": n, "val_bpb": b})
    print(f"[bigram Laplace]                bpb={b:.4f}  nats={n:.4f}")

    def fn_big_kn(ids):
        return log_big_kn[ids[:, :-1]]
    n, b, _, _ = eval_pure(val, fn_big_kn)
    runs.append({"tag": "v2_bigram_kn", "val_nats": n, "val_bpb": b})
    print(f"[bigram KN]                     bpb={b:.4f}  nats={n:.4f}")

    # Stupid Backoff trigram with KN bigram fallback.
    # For positions t>=2: query (prev1, prev2) = (x[t-1], x[t]) — but in the
    # standard "predict y[t] = ids[t+1]" indexing we need (ids[t-1], ids[t]).
    # Score(w) = c(prev1, prev2, w) / c(prev1, prev2) if seen,
    #         else 0.4 * p_KN(w | prev2)
    # We compute log-score then renormalize in eval_pure.
    def fn_sb_trigram(ids, max_probe=8):
        B, T1 = ids.shape; T = T1 - 1
        x = ids[:, :-1]
        log_score = np.zeros((B, T, V), dtype=np.float32)
        # Default: KN bigram (used for t<2 and for backoff)
        log_score[:, :, :] = log_big_kn[x]
        if T < 3:
            return log_score
        p1 = x[:, 1:-1].astype(np.uint32)
        p2 = x[:, 2:].astype(np.uint32)
        q = (p1 << 16) | p2
        # vectorized hash lookup with linear probe
        h = (q.astype(np.uint64) * 2654435761) & np.uint64(tri_size - 1)
        chosen = np.full(q.shape, -1, dtype=np.int64)
        for _ in range(max_probe):
            cand = tri_keys[h]
            match = (cand == q) & (chosen == -1)
            empty = (cand == np.uint32(0xFFFFFFFF)) & (chosen == -1)
            chosen = np.where(match, h.astype(np.int64), chosen)
            chosen = np.where(empty, -2, chosen)
            h = (h + 1) & np.uint64(tri_size - 1)
        found = chosen >= 0  # (B, T-2)
        # For each found context, compute log p_trigram = log(count / sum_count)
        # with simple Laplace floor (alpha=1) so unseen w in seen ctx aren't -inf.
        rows = np.where(found, chosen, 0).astype(np.int64)
        cnt = tri_counts[rows].astype(np.float32)        # (B, T-2, V)
        cnt_sum = cnt.sum(axis=-1, keepdims=True)        # (B, T-2, 1)
        cnt = cnt + 1e-3                                  # tiny smoothing
        cnt_sum = cnt_sum + 1e-3 * V
        log_tri = np.log(cnt) - np.log(cnt_sum)          # (B, T-2, V)
        # Stupid Backoff: where found, use trigram; else 0.4 * KN_bigram.
        # log(0.4) = -0.9163
        log_back = np.log(0.4) + log_big_kn[x[:, 2:]]    # (B, T-2, V)
        scores_sub = np.where(found[..., None], log_tri, log_back)
        log_score[:, 2:T, :] = scores_sub
        return log_score
    n, b, _, _ = eval_pure(val, fn_sb_trigram)
    runs.append({"tag": "v2_sb_trigram_kn_back", "val_nats": n, "val_bpb": b})
    print(f"[SB trigram + KN bigram backoff] bpb={b:.4f}  nats={n:.4f}")

    out = {"runs": runs}
    (RES / "pure_priors_v2.json").write_text(json.dumps(out, indent=2))
    print("wrote pocs/results/pure_priors_v2.json")


if __name__ == "__main__":
    main()
