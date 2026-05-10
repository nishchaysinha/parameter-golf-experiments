# Results — consolidated final tables

All numbers measured on FineWeb sp1024, validation = full 50,000-doc fixed split (62 M tokens). Eval at 64 batches × 4 sequences × 2048 tokens = 524,288 token sample (deterministic seed=0). Single-seed throughout — for a real leaderboard PR I'd want 3-seed at p<0.01.

## 1 · Trained-model results (val_bpb)

### 7.5 M small POC (6L × 384d, 400 steps, no RoPE/GQA/softcap, simple LR)

| Variant | val_bpb | Δ vs baseline |
|---|---:|---:|
| baseline | 2.2721 | 0 |
| + token-class reweight (top-32 weight 0.5) | 2.2770 | +0.0049 |
| + cache α=0.3 win=full | 2.1881 | −0.0840 |
| + cache α=0.3 win=512 | 2.1861 | −0.0860 |
| + cache α=0.1 | 2.2243 | −0.0478 |
| **+ bigram_residual training** | **2.1107** | **−0.1614** |
| + bigram_residual_gated (β learnable) | 2.1099 | −0.1622 |
| + bigram_residual + cache stacked | **2.0402** | −0.2319 |
| + unigram_residual | 2.2580 | −0.0141 |
| + lookahead t+2 aux | 2.2651 | −0.0070 |
| + trigram_residual (later found buggy) | 2.2702 | −0.0019 |
| + bigram_wrong (control) | 2.4207 | +0.1486 |
| + cache α=0.5 (over-mixed) | 2.2595 | −0.0126 |
| + cache α=1.0 (cache-dominant) | 2.8370 | +0.5649 |

### 21.4 M scale (11L × 416d × 8H/4KV, partial RoPE 16/52, RMSNorm, softcap=30)

**Phase 1 — 5000 steps, 16 train shards (1.6 B tokens), AdamW lr=3e-3**

| Configuration | val_bpb |
|---|---:|
| Plain (no add-on) | 1.5178 |
| + cache α=0.025, win=512 | 1.5139 |
| + cache α=0.05, win=512 | 1.5110 |
| **+ cache α=0.1, win=512** | **1.5086** |
| + cache α=0.15, win=512 | 1.5109 |
| + cache α=0.2, win=512 | 1.5181 |
| + cache α=0.3, win=512 | 1.5480 (over-mixed) |
| + trigram α=0.05 (no cache) | 1.5153 |
| + trigram α=0.10 (no cache) | 1.5163 |
| **+ cache α=0.1 + trigram α=0.05 (stacked, best)** | **1.5076** |

**Phase 2 — 10000 steps, 32 train shards (3.2 B tokens), same hparams**

| Configuration | val_bpb | Δ vs Phase 1 same config |
|---|---:|---:|
| Plain | 1.5321 | +0.0143 (regression) |
| + cache α=0.1, win=512 | 1.5133 | +0.0047 |
| + trigram α=0.05 | 1.5299 | — |
| + cache + trigram (stacked) | 1.5126 | +0.0050 |

The 10K-step run *regressed* relative to 5K because the LR schedule was tuned for 5K (15% warmdown over 750 steps, peak held for 4250 steps). At 10K the model holds peak LR for 8500 steps and the 1500-step warmdown isn't enough to recover. **Hyperparameters need re-tuning when you scale steps; you can't just multiply.**

### Pure-prior eval (no model) for reference

| Predictor | val_bpb (sp1024 val) |
|---|---:|
| Unigram | 2.999 |
| Bigram (Laplace, per-prev α) | 2.105 |
| Bigram (Modified Kneser–Ney, D=0.75) | 2.104 |
| **SB trigram + KN bigram backoff (top-16K contexts)** | **1.945** |

## 2 · The two ideas worth shipping

### Idea 1 — In-context bigram cache at eval

```
For each chunk: maintain a (V, V) matrix of bigram counts
  scoped to the current chunk only, reset at BOS (id=1).
For each prediction position t:
  blend = α × log(softmax(counts[ids[t]] + 1e-3))
  logits[t] += blend.
```

Tested at:
- 7.5 M (6L) small scale: Δ −0.086 BPB at α=0.3
- 21 M Phase 1 (5K): Δ −0.0092 BPB at α=0.1
- 21 M Phase 2 (10K): Δ −0.0188 BPB at α=0.1

**Optimum α decreases as the model gets stronger** (from 0.3 at 7.5 M to 0.1 at 21 M). The cache "fills in" weaknesses; stronger models leave fewer gaps. At every scale tested, the win is positive and unconditional.

Artifact cost: **0 bytes** (online state at eval, computed from already-scored tokens).

### Idea 2 — Static SB-trigram bias at eval

```
Build offline: top-K (prev1, prev2) contexts (K=16384 covers 77.5% of training-set
  trigram tokens), store conditional log-prob row per context. KN-smoothed bigram
  fallback at weight 0.4 for unseen contexts (Stupid Backoff scoring).
At eval:
  bias = α × log_score_SB[(ids[t-1], ids[t])]
  logits[t] += bias.
```

Tested at 21 M Phase 1 (5K):
- Solo: Δ −0.0025 BPB at α=0.05
- Stacked on cache (α=0.05): −0.0010 BPB on top of cache → ~40% additivity

Artifact cost: ~134 MB at int32, ~33 MB at int8, ~16 MB at int4 (fits the 16 MB cap with tighter top-K and careful packing). Storage shape (K, V) where V=1024.

## 3 · Ideas that didn't work, with reasons

### Bigram-residual training (CE over `softmax(model_logits + log_bigram[prev])`)

- 7.5 M scale: looked great (Δ −0.16 BPB).
- 21 M scale: gated variant tested in Phase 2; β stayed at ~1.0 (couldn't escape the prior crutch); val@500 worse than baseline by 0.118 BPB. Killed.
- Diagnosis: at small scale the model is *below* the bigram floor (bigram alone gets 2.105, our 7.5 M baseline gets 2.272). Adding the prior gives the small model the bigram for free. At scale the model is *above* the bigram (21 M gets 1.518); adding the prior at training time is a constraint, not a help.

### Token-class loss reweighting

- 7.5 M scale, top-32 weight 0.5: Δ +0.005 (slight regression).
- The intuition was sound (don't waste capacity on punctuation), but the implementation was too coarse. A more careful version (per-token-frequency-bin weighting, or dynamic per-step rebalancing) might still help; this exact form did not.

### Lookahead t+2 auxiliary head

- 7.5 M scale: Δ −0.007 (within noise).
- Doubled training wallclock due to the second-head forward+backward.
- The aux head was the same width as the main head; it competed for parameters rather than augmenting them.

### Unigram-residual training

- 7.5 M scale: Δ −0.014.
- Confirms the value of bigram-residual is the *prev-token conditioning*, not "any prior". Removing the conditioning gives a much weaker prior and a much smaller win.

### Standalone trigram-residual training (D2)

- 7.5 M scale: showed null in the suite.
- Two reasons: (1) original implementation had a key-packing bug — the trigram never fired (caught later when the same bug appeared in the v2 prior eval). (2) Even with the fix, the sparse top-K trigram only fires on ~22% of positions; the rest get zero bias. Effectively a much smaller prior than the dense bigram.

### Wrong-bigram control (C1, row-permuted prior)

- 7.5 M scale: Δ +0.149 (clearly worse than baseline).
- Diagnostic, not a product. Confirms the prior content matters; the bigram-residual gain isn't regularization.

### E1 scale preview (12L × 512d at 400 steps)

- Confounded — 22 M model at 400 steps is severely undertrained.
- The same undercount-step problem reappeared at 10K-step Phase 2.
- Real scaling tests need proportional steps.

## 4 · Best Mac-side number reached

**val_bpb = 1.5126** at:
- 21.4 M params (11L × 416d × 8H/4KV × MLP 4×)
- 10000 training steps × 8192 tokens/step (single Apple Silicon GPU, 4 h)
- 32 train shards = 3.2 B unique training tokens
- + In-context cache at α=0.1, window=512, reset at BOS
- + Static SB-trigram + KN bigram backoff bias at α=0.05

For perspective:
- Naive baseline on the leaderboard: 1.2244
- SOTA on the leaderboard: 1.0565 (using 8×H100, Muon, GPTQ, TTT, CaseOps tokenizer, parallel residuals, depth recurrence, etc.)
- Pure unigram (no model): 2.9980
- Pure bigram + chunk cache (no model): 2.0344

The Mac-side number is ~0.45 BPB behind SOTA. Most of that gap is compute (8×H100 vs 1×M-series, 600 s vs 4 h on much faster silicon) and tokenizer (sp8192 + CaseOps shaves ~0.05–0.10 BPB on its own). The **techniques validated** here would stack on top of the SOTA stack.

## 5 · Recommended SOTA-track PR

In priority order:

**Tier 1 — In-context cache at eval (ship as a standalone PR):**
- α=0.1, window=512, reset at BOS.
- Zero artifact bytes.
- Use only on already-scored tokens to comply with the TTT rules.
- ~30 lines of eval-loop change.
- Expected lift at SOTA scale: 0.001–0.003 nats (consistent with [PR #2135](https://github.com/openai/parameter-golf/pull/2135)'s n-gram add at eval).

**Tier 2 — Static SB-trigram + KN-bigram-backoff logit bias at eval (stack on Tier 1):**
- α=0.05, top-16K contexts, KN bigram (D=0.75) for fallback at weight 0.4.
- ~16 MB artifact slice at int4 packing, requires extra compression (lrzip ZPAQ) to fit the model + this in 16 MB total.
- Expected additional lift: ~0.0005–0.0015 nats stacked on Tier 1 (lower than solo because of cache overlap).

**Drop:** gated bigram-residual training, token-class reweighting, lookahead t+2, unigram-residual, standalone trigram-residual.

## 6 · Caveats before claiming this scales

1. **Single seed throughout.** The leaderboard's 0.005-nat win bar requires p<0.01 across 3 seeds. None of these deltas have been validated to that bar.
2. **sp1024 vocab; the leaderboard uses sp8192 + CaseOps.** The cache mechanism ports trivially (it's tokenizer-agnostic). The trigram artifact would need to be rebuilt and re-quantized; storage scales as (V², V) which at sp8192 is 64 MB at int4 — needs much tighter top-K.
3. **In-context cache memory:** at sp8192 a (V, V) running matrix is 256 MB per batch element at fp32. Real implementation needs sparse top-K rows or different state (e.g. per-prev top-32 next-token list) to fit in attention-style activation memory.
4. **The seq=2048 → seq=2560+ migration** that the SOTA does at eval changes the cache contribution. Larger windows = more in-window repeats = more cache value. Worth re-measuring at the eval seq the leaderboard actually uses.
5. **The 10K-step run was a useful negative result on hyperparameter scaling, not a result on the underlying ideas.** The cache and trigram contributions are valid; the absolute baseline number being slightly worse than the 5K run is a schedule mistake, not an indictment of the techniques.
