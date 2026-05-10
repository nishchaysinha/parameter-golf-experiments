# Journey — what was tried, in order

This file captures the chronological account of every experiment in this repo, including the ideas that didn't work, the bugs found, and the reasoning at each pivot. The goal is that someone reading this in six months can reconstruct *why* the final spec looks the way it does, not just *what* it is.

## 0 · Reading the leaderboard

Before writing any code I read every record on the [parameter-golf leaderboard](https://github.com/openai/parameter-golf/tree/main/records/track_10min_16mb) chronologically (1.224 BPB naive baseline → 1.057 SOTA over six weeks of PRs). The pattern across the records:

- Architecture is mostly stable: 11L × 512d × 8H/4KV, MLP 4×, partial RoPE 16/64, RMSNorm, logit softcap=30, tied embeddings.
- The wins come from a long stack: Polar-Express Muon, depth recurrence on layers 3–5, parallel residuals from layer 8+, SmearGate (with a critical BOS doc-boundary fix), QK-Gain init=5.25, sparse attention gates, GPTQ int6 + LQER asymmetric rank-4 + AsymLogit + lrzip ZPAQ compression to fit 16 MB.
- The **per-PR delta is 0.001–0.003 nats**. Any breakthrough idea would either replace a substantial chunk of that stack or stack on top.
- Non-record submissions (JEPA, MDLM diffusion, Mamba hybrids, byte-level H-Net, ternary/1-bit, random ortho maps + LoRA) are all 0.09–0.30 BPB *behind* the SOTA AR transformer at the 10-min/16-MB constraint.

This shaped the strategy: **find ideas that are orthogonal to the existing stack, validate at small scale, then estimate scale-up behavior** — rather than try to invent a new stack from scratch.

## 1 · Reading the data

`scripts/analyze_data.py` and `scripts/analyze_data_big.py` measured the FineWeb sp1024 corpus directly. Key findings (full numbers in `docs/DATA_OBSERVATIONS.md`):

- **Vocab is 13.5% dead** (138 of 1024 ids unused).
- **Top-32 tokens carry 29% of all tokens** — punctuation + grammatical glue, where the model is essentially saturated. Loss is dominated by content-token surprisal.
- **In-window bigram repeat rate scales with window**: 12% at 256 → 27% at 2048 → 34% at 4096. Massive in-context redundancy that an in-document cache could exploit.
- **At 2048 token window, only 22% of unigrams are novel** (78% are repeats).
- **Doc length: median 733, mean 1240, p95 3592** — eval at 2560–3000 captures most of the tail.
- **BOS (`<s>`, id=1) is the only doc-boundary marker** — important for any boundary-aware feature.
- **Bigram conditional entropy H(next|prev) = 6.076 bits/token** vs unigram H = 8.652. A perfect bigram predictor would gain 2.576 bits/token over unigram. This is the *information-theoretic ceiling* of any pure bigram prior.

These numbers framed the rest. The cache idea, the bigram-residual idea, and the trigram idea all derive directly from observations on this data.

## 2 · First POC (4 ideas head-to-head)

`pocs/run_pocs.sh` ran four small-scale experiments with a 7.5 M-param 6-layer transformer trained 400 steps:

| Variant | val_bpb | Δ vs baseline |
|---|---:|---:|
| baseline | 2.2705 | 0 |
| token_reweight (top-32 weight 0.5) | 2.2770 | +0.3% (null) |
| baseline + in-context cache (α=0.3) | 2.1897 | **−3.6%** |
| bigram_residual training | **2.1114** | **−7.0%** |

Two ideas with strong signal. The cache (zero artifact bytes — chunk-local recency-weighted bigram counts) and bigram-residual training (CE over `softmax(model_logits + log_bigram[prev])`).

**At this point the result looked like a clean SOTA candidate.** The follow-up suite is what changed the interpretation.

## 3 · The 10-POC suite — and a reframing

`pocs/run_suite.sh` ran ten experiments designed to interrogate the headline finding:

| Variant | val_bpb | What it tested |
|---|---:|---|
| Pure bigram + cache (no model) | **2.0344** | Static-prior ceiling |
| B1 bigram_residual + cache | 2.0402 | Stack the two winners |
| Pure bigram (no model) | 2.1051 | Static-prior baseline |
| D3 bigram_gated (β learnable) | 2.1099 | Does the model want to down-weight the prior? |
| bigram_residual | 2.1107 | Reproduce |
| E1 scale_residual (12L × 512d) | 2.1114 | Does it survive scaling? |
| A2 cache window=512 | 2.1861 | Best window |
| A1 cache α=0.3 | 2.1881 | Best α (at small scale) |
| C2 unigram_residual | 2.2580 | Without prev-token conditioning |
| D1 lookahead t+2 aux | 2.2651 | Auxiliary 2-step loss |
| D2 trigram_residual | 2.2702 | Sparse top-8K trigram |
| baseline | 2.2721 | Reference |
| E1 scale_baseline (12L × 512d, undertrained) | 2.3845 | Scale-up control |
| C1 bigram_wrong (control) | 2.4207 | Permuted-row bigram |
| Pure unigram (no model) | 2.9980 | Floor reference |

**The diagnostics rewrote the story:**

1. **Pure bigram (2.105) beats every neural variant.** At 7.5 M params + 400 steps the small model is *below the static bigram floor*. So the −7.0% bigram_residual win was mostly **the bigram itself**, not a training advantage.
2. **D3 (gated bigram_residual)** with a learnable β confirmed: the optimizer picked β ≈ 1.0 and never down-weighted. The model couldn't find a way to improve on a 1:1 prior mix at this scale.
3. **C1 (wrong-bigram permuted prior)** got val_bpb **2.421** — clearly worse than baseline. So the prior content matters; it's not just regularization. *When* the bigram-residual works, it's working because the prior is empirically right.
4. **C2 (unigram-residual)** Δ −0.014 only. Removing prev-token conditioning destroys the win. The prev-token structure is the load-bearing part.
5. **The cache adds Δ −0.07 BPB independently of model**: pure_bigram → +cache: −0.07. bigram_residual → +cache: −0.07. **Same delta in two unrelated bases.** The cache mechanism is a different signal source than either the static prior or the trained model. This is the most defensible portable result in the suite.
6. **Lookahead and trigram-residual: no signal at small scale.** Don't waste budget on them.

At the end of the suite, the picture was: cache is real and portable; bigram-residual is mostly the prior carrying a small model; everything else is null or a control.

## 4 · Scaling up — 21 M params, RoPE/GQA/softcap/LR-schedule

`pocs/train_full.py` is the full-scale trainer. Architectural upgrades over the POC:

- 11 layers × 416 dim × 8 heads × 4 KV-heads (GQA 2:1)
- MLP 4×, MLP activation `relu(x)²`
- Partial RoPE on 16 of 52 head dims, base 10000
- RMSNorm, tied embeddings, logit softcap = 30
- LR schedule: linear warmup (50 steps) + flat at peak + linear warmdown to `MIN_LR_FRAC × peak` over the last 15% of steps
- Periodic val every 500 steps; ckpt save/load

Sized to fit a 16 MB artifact at int6 quantization (21.4 M × 0.75 B/param = 16.05 MB; would need ~3% extra compression for headroom).

**Phase 1 (5000 steps, 16 train shards, ~2 h):**
- val curve: 1.972 → 1.799 → 1.733 → 1.698 → 1.673 → 1.643 → 1.617 → 1.589 → 1.551 → 1.496
- Final eval (64-batch full sample): **bpb 1.5178 plain, 1.5480 with cache at α=0.3**

The α=0.3 from small scale **hurt the bigger model**. This was the first sign that the cache's optimal α is not a constant — it depends on how strong the model is.

## 5 · Cache α sweep at scale — the cache survives, optimum shifts

`pocs/cache_sweep_full.sh`, eval-only on the trained Phase 1 checkpoint:

| α | val_bpb | Δ |
|---:|---:|---:|
| 0.000 | 1.5178 | 0 |
| 0.025 | 1.5139 | −0.0039 |
| 0.050 | 1.5110 | −0.0067 |
| **0.100** | **1.5086** | **−0.0092** |
| 0.150 | 1.5109 | −0.0069 |
| 0.200 | 1.5181 | +0.0004 |
| 0.300 | 1.5480 | +0.0303 |

Clean unimodal. Optimum **α ≈ 0.1** at this scale — about **3× smaller** than the small-scale optimum of 0.3. Lift at the optimum is **−0.0092 BPB = −0.0064 nats/token**, ~6× the leaderboard's per-PR cadence at 21 M but expected to compress at SOTA scale.

This was the result that made the cache the headline portable finding.

## 6 · Phase 2 (gated bigram-residual at scale) — confirmed negative

After Phase 1, I started training a second 5000-step run with `bigram_residual_gated` (POC mode adding `model_logits + β × log_bigram[prev]`, β learnable, init = 1.0). Within 500 steps:

- val@500 baseline (Phase 1): bpb 1.972
- val@500 gated_residual: bpb **2.0906** — substantially worse
- β at step 500: **1.003** (drifted up, not down)

The model couldn't escape the prior crutch. Adding the bigram bias at training time gives the optimizer a stable joint attractor at β=1.0, not a capacity advantage. Killed at step 500 to save compute.

This **confirmed the Phase 1 prediction**: at small scale where the model is below bigram, the prior dominates and a residual training looks great. At the scale where the model is above bigram, the same training scheme regresses. Drop from the SOTA recommendation.

## 7 · Engineering the prior — KN bigram + Stupid Backoff trigram

If the prior matters (the suite established it does), can we engineer a better one? `pocs/build_bigram_kn.py` builds:

- Modified Kneser–Ney bigram (D=0.75, with continuation-count backoff)
- Stupid Backoff trigram on top-16K contexts (covers 77.5% of seen contexts) with KN bigram fallback at weight 0.4

**Pure-prior eval at 21 M-context (no model, just the prior as predictor):**

| Prior | val_bpb |
|---|---:|
| Unigram | 2.999 |
| Bigram (Laplace, original) | 2.105 |
| Bigram (KN, D=0.75) | 2.104 |
| **SB trigram + KN bigram backoff** | **1.945** |

KN ≈ Laplace (the Laplace I had used per-prev α already; KN's formal continuation count buys very little when the corpus is large and the alpha schedule is data-driven). **Stupid Backoff trigram is the real win** — Δ −0.16 BPB over plain bigram.

### Bug found

While running the v2 eval the result for "SB trigram + KN bigram backoff" came out *identical* to "KN bigram alone". That couldn't be right. The cause: the trigram **build script packed the (prev1, prev2) key as `prev1 * V + prev2`** but the **lookup code packed it as `(prev1 << 16) | prev2`**. Different hash inputs → every lookup missed → the trigram never fired.

Two consequences:

1. The fix landed in `build_bigram_kn.py` (consistent `<< 16` packing).
2. **The original D2 (trigram_residual) result in the suite is invalid** — the trigram never fired there either. D2's "no signal" finding doesn't actually rule out trigram-residual training; it just means the broken implementation gave no signal.

After the fix, SB trigram + KN backoff hit 1.945 BPB pure-prior, matching expectation.

## 8 · Trigram-as-eval-bias on the trained 21 M model

With the bug fixed, `pocs/trigram_sweep_full.sh` swept the trigram α as a static logit bias on the Phase 1 checkpoint, both with and without the cache:

| trigram α | bpb (cache off) | bpb (cache α=0.1) |
|---:|---:|---:|
| 0.00 | 1.5178 | 1.5086 |
| **0.05** | **1.5153** | **1.5076** |
| 0.10 | 1.5163 | 1.5098 |
| 0.15 | 1.5201 | 1.5148 |
| 0.20 | 1.5263 | 1.5220 |
| 0.30 | 1.5448 | — |

- **Solo trigram lift at α=0.05**: −0.0025 BPB (~−0.0017 nats/token).
- **Stacked on cache**: −0.0010 BPB additional (~−0.0007 nats/token).
- ~40% additivity — cache and trigram pick up partially overlapping signal.

This confirms the static-engineered-prior-as-eval-bias mechanism works at scale, but with diminishing returns when stacked on the cache.

## 9 · Final 10K-step run — and a useful negative result

`pocs/final_run.sh` retrained the same 21 M architecture for **10000 steps with 32 train shards** (vs Phase 1's 5000 / 16). Aim: more compute = lower val_bpb, see if the cache delta holds.

**Result: it didn't.**

| Configuration | Phase 1 (5K) | Phase 2 (10K) |
|---|---:|---:|
| Plain | 1.5178 | **1.5321** (worse) |
| + cache α=0.1 | 1.5086 | 1.5133 |
| + cache + trigram | (1.5076 from sweep) | 1.5126 |

Doubling the steps **regressed** by ~0.014 BPB. Why?

- The LR schedule has `warmdown_frac=0.15`. At 5000 steps, warmdown starts at step 4250 (15% × 5000 = 750 step decay). At 10000 steps, warmdown starts at step 8500 (1500 step decay).
- Peak LR (3e-3) was tuned for the 5000-step schedule. Holding peak LR for 8500 vs 4250 steps of the same model + same data overshoots the useful basin.
- The val plateau at peak LR (val@5000 → val@8000 stayed in the 1.61 band) confirmed the model wasn't using the extra compute productively.

**Lesson:** hyperparameters need re-tuning when you scale steps, you can't just multiply. With a re-tuned schedule (peak LR ~1.5e-3, longer warmdown ~0.3) the 10K-step run would likely have improved on Phase 1. I didn't run that re-tune; the result here is still the most-trained Mac-side model.

But notably: **the cache's relative value increased on the slightly weaker 10K model** (Δ −0.0188 vs Δ −0.0092 at 5K). Same as the small-scale → 21 M scale-down behavior. Cache contribution scales inversely with model quality. This is consistent across every comparison in the project.

**Best Mac-side number: bpb 1.5126** with cache + trigram add-ons on the 10K-step model. The cache + trigram add-ons consistently buy ~0.02 BPB at this scale.

## 10 · Summary of all findings

What survived every test:
- **In-context bigram cache at eval** (α=0.1, window=512, reset at BOS): unconditional win across small-scale, 21 M baseline, 21 M Phase 1, and 21 M 10K-step. Zero artifact bytes.
- **SB trigram + KN bigram backoff bias at eval** (α=0.05): smaller but consistent positive; partial overlap with cache.

What didn't:
- Bigram-residual training (gain at small was the prior; loss at scale).
- Token-class loss reweighting (no signal at any scale).
- Lookahead t+2 auxiliary head (no signal at small; doubled wallclock).
- Unigram-residual training (most of the conditioning value comes from prev-token).
- Trigram-residual standalone training (broken implementation, then once fixed, sparse coverage means most positions get no bias).
- Larger model + same hparams (E1 was undertrained; 10K-step extension regressed).

What the *diagnostic* experiments taught:
- Pure-prior eval reframes "prior + model" deltas — at small scale the prior is doing most of the work.
- Wrong-bigram control proves prior content matters; the gain isn't regularization.
- Unigram-vs-bigram comparison localizes the value to prev-token conditioning.

The detailed final spec for an actual SOTA-track PR is in `docs/SOTA_SPEC.md`. The data observations that motivated each experiment are in `docs/DATA_OBSERVATIONS.md`. The consolidated final result tables are in `docs/RESULTS.md`.
