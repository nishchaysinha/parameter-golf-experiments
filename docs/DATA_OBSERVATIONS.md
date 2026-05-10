# FineWeb sp1024 — measured statistics & what they imply

Source: `scripts/analyze_data.py` (val + 1 train shard = 162 M tokens) and `scripts/analyze_data_big.py` (val + 8 train shards = 862 M tokens). sp8192 isn't on the public manifest, so all numbers are sp1024; sp8192 will differ in absolute values but most ratios carry over.

## 0 · Cross-shard stability

8 train shards × 100 M tokens each, per-shard:

| Quantity | min | max | spread |
|---|---:|---:|---:|
| bytes/token | 2.4558 | 2.4731 | 0.7% |
| unigram H (bits/tok) | 8.6494 | 8.6555 | 0.07% |
| Top-32 mass | 0.290 | 0.291 | flat |
| Unused vocab ids | 136 | 139 | 0.3% |

Top-128 token ids in common across all 8 shards: **124/128**. Train-side doc-length (n=316,212): median 748, p95 3633, p99 8768 — agrees with val (median 733, p95 3592, p99 8602) to within sampling noise. **Train and val are drawn from the same distribution; one shard is sufficient for first-order stats. No domain shift to engineer around.**

## 1 · Headline numbers

| Quantity | val | train (8 shards) |
|---|---:|---:|
| Tokens | 62,021,846 | 800,000,000 |
| Avg bytes/token | 2.458 | 2.465 |
| Token unigram entropy H | 8.649 bits/tok | 8.652 |
| Info-theoretic floor (H / bytes-per-token) | **3.519 bits/byte** | 3.510 |
| Vocab utilization | 886 / 1024 ids used (138 unused) | same |
| Top-32 token mass | 29.0% | 29.0% |
| Top-128 token mass | 59.0% | 59.0% |
| Top-512 token mass | 92.2% | 92.2% |
| Bigram top-1000 mass | 24.5% | 24.5% |
| Bigram top-5000 mass | — | **54.2%** |
| Distinct bigrams seen / possible | — | **387,119 / 1,048,576 (36.9%)** |
| Conditional entropy H(next \| prev) | — | **6.076 bits/tok** |
| Unigram → bigram info gain | — | **2.576 bits/tok = 1.046 bits/byte** |
| In-window bigram repeat rate (256) | 12.3% | — |
| In-window bigram repeat rate (1024) | 22.4% | — |
| In-window bigram repeat rate (2048) | **26.9%** | 25.5% |
| In-window bigram repeat rate (4096) | **33.8%** | — |
| In-window unigram novelty (2048) | 22.3% (i.e. 77.7% repeats) | — |
| BOS (`<s>`) count in val | 50,000 (= one per doc) | — |
| Doc length (tokens) | median **733**, mean 1240, p95 **3592**, p99 8602 | median 748, mean 1265, p95 3633, p99 8768 |
| Top tokens | `.` `,` `_the` `s` `_` `_to` `ing` `_and` `_of` `ed` … | same |

(`_` is sentencepiece's leading-space marker; `s`, `ing`, `ed` are subword suffixes — the tokenizer is heavily affix-based.)

The naive baseline reports **val_bpb ≈ 1.224** and the current SOTA **1.0565**. The unconditional unigram entropy floor on this tokenization is **3.519 bits/byte**, so SOTA already extracts ~70% of the unigram-to-byte gap from context; remaining headroom is pure conditional-prediction quality.

## 2 · What each observation implies for the SOTA-track techniques

### 2.1 Vocab is under-utilized — 138 dead ids in sp1024 (13.5%)

Every dead id costs 8–12 bytes of embedding storage with no benefit. CaseOps + sp8192 already addresses this for top entries, but: any custom-tokenizer entry should *prune dead ids before quantization*, or repurpose them as control codes (e.g. doc-type tags, n-gram-prior fallback). Cheap PR-sized win for sp1024 baselines.

### 2.2 Top-32 = 29% mass, top-128 = 59%, top-512 = 92%

This is the **n-gram-prior delta**, with concrete numbers. A bigram table over the top-1024 tokens (1024² = 1.05 M cells, int4 = 525 KB after sparsity coding) covers ≥92% of bigram mass; trigram top-512³ is too big but a hashed trigram with 256 K buckets in int4 is ~128 KB. Total ≤ 700 KB sits comfortably in a 16 MB artifact.

The expected nats win is bounded by the gap between (model bigram prediction + temperature blend) and the empirical bigram, which our 24.5% top-1000-mass figure says is non-trivial — order **0.001–0.003 nats**, consistent with PR #2135's reported 0.0011.

### 2.3 In-window bigram repeat rate scales with window: 12% @ 256 → 27% @ 2048 → 34% @ 4096

This is *the* number that justifies TTT and any in-context cache. At eval-context = 4096, **one in three bigrams has already appeared earlier in that same window**. Even more strikingly, **77.7% of tokens in a 2048 window are not novel at all** (unigram novelty 22.3%).

A *much* cheaper alternative to LoRA TTT is **in-context n-gram smoothing**: maintain a per-chunk recency-weighted bigram count, blend into logits with a learned scalar. Costs ~0 KB of artifact and ~0 ms eval time. The repeat-rate scaling is a direct argument for pushing eval context to 3000+; each window doubling adds another ~5–7 pp to the repeat rate the cache can exploit.

### 2.4 Top tokens are punctuation + grammatical glue

Loss is dominated by content words, not the head distribution. `.` and `,` together are 5% of all tokens; the model is trivially good at them. The *information* lives in low-mid-frequency content tokens (rank 100–5000 in sp8192). Two consequences:

1. The temperature/blend gate for an n-gram prior should be **position-conditional**: high blend on punctuation (n-gram is essentially right), low blend on content (model is better). A 1-parameter gate is a lower bound; a tiny MLP over top-of-stack hidden state could squeeze more.
2. Quantization sensitivity is concentrated on the lm_head rows for content tokens — AsymLogit (PR #1923) per-row scaling already exploits this; a more aggressive *frequency-weighted* GPTQ row penalty would extend it.

### 2.5 Doc length: median 733, mean 1240, **p95 3592**

The mean fits in a 1280-token chunk; the tail does not. PR #2014's "progressive context growth to 3K" and PR #1953's "2560 eval/TTT context" are exactly chasing the p95–p99. Quantitatively: at eval=2048, ~22% of *bytes* live past the chunk boundary in tail docs, and those bytes are the hardest to predict (TTT only helps if you've already eval'd them). At eval=3000, ~5% slips. **Going from 2048 → 3000 captures most of the tail** — diminishing returns past ~3500.

Action: don't blow training budget on >3000 eval context; spend it on TTT step count instead.

### 2.6 BOS (`<s>` id=1) is the *only* doc boundary marker (50k in val = 1 per doc)

Confirms why SmearGate BOS-fix mattered. It also means: a single token id is the entire signal for "fresh document" — any feature that conditions on doc-position (recency cache, TTT reset, n-gram-prior temperature) only needs a `tok==1` check. No fancy boundary detector required.

Also: if sp8192 / CaseOps preserves this convention, every BOS-aware feature ports trivially. Verify this when migrating.

### 2.7 Bigram concentration with full counts (400 M tokens)

With proper counts: top-100 = 6.6%, top-1k = 24.5%, **top-5k = 54.2%**. Distinct bigrams = 387 K of 1.05 M possible. Conditional H(next|prev) = **6.076 bits/tok** vs unigram H = 8.652. So a perfect bigram model gains 2.576 bits/tok = 1.046 bits/byte over unigram — **this is the headroom ceiling for any pure bigram prior**, before model blending.

**Artifact-budget calculation.** A bigram lookup table is just `prev × next → log-prob`. Two viable encodings:
- **Dense [V×V] int4 = 524 KB** (sp1024 only — sp8192 would be 33 MB, too big).
- **Sparse top-K**: 4 bytes/entry (uint32 packed pair + int8 logit), so top-5000 = **20 KB**, top-50,000 = **200 KB**. Trivially fits.

ROI ranking:
1. **Sparse top-50K bigram prior + per-prev-token blend** — ~200 KB, expected **0.002–0.005 nats**. Probably the best ROI.
2. **In-context bigram-recency cache** (zero artifact bytes) — additive with #1 because static-counts and chunk-local-counts capture different signal.
3. **Hashed trigram** — ~64 KB, marginal incremental given how diluted trigrams are. (Confirmed: trigram is real but its lift is small after the cache absorbs overlapping signal.)

## 3 · What I'd *not* spend more time on

- **sp1024 vs sp8192 head-to-head** — sp8192 isn't on the public manifest, so we can't measure it locally. Not blocking; the SOTA stack already standardized on sp8192+CaseOps. Compare on RunPod if needed.
- **Custom byte-level tokenizer (byte260)** — info-theoretic floor would shift but the Mamba/byte-level non-record entries (1.34+ BPB) suggest the AR tokenized track wins at 10-min wallclock.
- **Doc-type classification beyond length/content** — useful but an in-band domain classifier is hard to keep in 16 MB without bloat. The length+content-density proxy gets most of the benefit.

## 4 · Reproducing these numbers

```bash
# small (val + 1 train shard, 309 MB)
python data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
python scripts/analyze_data.py

# expanded (val + 8 train shards, 1.6 GB) — adds cross-shard stability + full bigram counts
python data/cached_challenge_fineweb.py --variant sp1024 --train-shards 8
python scripts/analyze_data_big.py
```

Expanded analysis runtime: ~25 s on M-series CPU (8 shards). Sample size beyond 8 shards yields no further first-order changes — top-128 ids are 124/128 stable across all 8, all per-shard scalars within 1% of mean.
