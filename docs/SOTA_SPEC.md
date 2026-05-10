# SOTA-track spec — proposed leaderboard PR

Target: **val_bpb < 1.055** under the 16,000,000-byte / 10-min-on-8×H100 / 10-min-eval rules.

Current leaderboard SOTA: **1.0565** (PR #2135, May 2026). The frontier compounds ~0.001 nats per accepted PR. A clean win needs ≥0.005 nats over 1.0565 → target **≤1.0515** with p<0.01 over 3 seeds.

This spec combines every technique that has paid off on the leaderboard (the load-bearing base) plus the two ideas validated by the experiments in this repo.

---

## 1 · The proven load-bearing base (inherited, not novel)

All of these are independently confirmed on the 10-min board. Treat as the substrate; do not regress them.

### 1.1 Architecture
- **11 layers × 512 dim × 8 heads / 4 KV-heads** (GQA 2:1), tied embeddings.
- **MLP 4×** (2048), activation **LeakyReLU(0.5)²**.
- **Partial RoPE** on 16/64 head-dims, base 10000, YaRN-style scaling for eval-time long context.
- **Per-layer LN scale** ~ 1/√(layer+1); **logit softcap = 30.0** (Gemma2-style).
- **QK-Gain init = 5.25** per head (learned).
- **Depth recurrence:** layers 3–5 looped ×2, gated on at training fraction ≥ 0.35.
- **Parallel attn/MLP residuals** from layer 8+ (two-lane routing).
- **XSA on all 11 layers** (FlashAttention-3 backend).

### 1.2 Attention gating
- **SmearGate** (causal-mean position-mix gate, window=12) **with BOS/document-boundary mask** — must not leak across docs.
- **SparseAttnGate** (per-head narrow output gate, scale 0.5).
- Per-head **AttnQuantGate** with int8-per-row routing.

### 1.3 Tokenizer & data
- **SentencePiece SP8192** trained on FineWeb.
- **CaseOps** lossless bijective case transform with 4 operator tokens (`TITLE / ALLCAPS / CAPNEXT / ESC`).
- **Per-token byte sidecar** so val_bpb is computed on the *original UTF-8 byte stream* — this is the only legal way to use CaseOps. Verify the sidecar in CI.
- Coprime-stride multi-shard loader (no within-batch repetition).

### 1.4 Optimizer / schedule
- **Polar-Express Muon** on matrix params (5 per-iteration minimax Newton–Schulz tuples), Adam on embeddings (lr=0.03) and scalars (lr=0.02).
- Matrix LR **0.026**, β2 = 0.99, weight decay tapered late.
- 20-step linear warmup, warmdown frac 0.85, **MIN_LR floor = 0.10** (do not decay to zero).
- Grad clip 0.3; per-tensor σ-clips: MLP 11.5σ, attn 13σ, embed 14–15σ.
- **Fused softcapped CE** Triton kernel (training-only).
- 524,288 tokens/step; ≈ 4,900 steps in 600 s (≈ 122 ms/step).

### 1.5 Quantization & artifact
- **GPTQ int6** matrices, **int7** embeddings, **int8** gate tensors.
- **LQER-Asymmetric rank-4** error correction on the top-3 worst-fit tensors (4-bit factors).
- **AWQ-lite** salient-channel scaling mixed into the GPTQ pass (PR #1908 lineage).
- **AsymLogit** per-row asymmetric quant on the lm_head / tied unembed (PR #1923 lineage).
- Per-group **lrzip ZPAQ** with L1-similarity row reordering on hot tensors; brotli fallback elsewhere.
- `GPTQ_RESERVE_SECONDS=8.0` so hessian collection finishes by ~595.5 s.
- `GPTQ_CALIBRATION_BATCHES=32` (PR #2135 confirmed this is the sweet spot — 8/16 underfit, 64 wastes the budget).
- Code minified (`python-minifier`) before counting bytes; target ~15.95 MB.

### 1.6 Eval & test-time training
- Eval seq length **2560–3000** (progressive context growth from PR #2014), stride 64.
- **Score-first phased TTT**, 3 phases at doc boundaries 833 / 1666 / 2500, max prefix ~2,500 docs.
- **Per-doc LoRA reset**, rank 80 on Q/K/V/O/MLP+lm_head, alpha 144.
- LoRA Adam β2=0.99, weight decay 0.5, lr 0.75.
- **Score logits BEFORE the LoRA SGD step on each chunk** (this is what makes TTT legal).
- Long-context **no-Q/V TTT mask** (PR #1953): TTT only updates O/MLP/lm_head adapters, freezing Q/V to stabilize long-context attention.
- TTT budget ~470 s of the 600 s eval cap.

---

## 2 · Proposed deltas (the new contribution)

Each delta is small, isolated, and falsifiable. Land them one PR at a time; do not stack until each passes p<0.01 over 3 seeds vs the predecessor.

### Δ A — In-context bigram cache at eval (Tier-1, validated)

**Premise.** At eval-context = 4096, ~34% of bigrams have already appeared earlier in the same window. The model knows training-time bigram structure but cannot know *this document's* recency statistics. A chunk-local bigram cache captures that signal at zero artifact cost.

**Mechanism.**
- Per-chunk `running[V, V]` int counts, accumulated as eval proceeds.
- Reset at BOS (id=1; the only doc-boundary marker, verified in `docs/DATA_OBSERVATIONS.md`).
- For prediction at position t with `prev = ids[t]`, blend `α × log_softmax(running[prev] + 1e-3)` into the model logits.
- Use **only on already-scored tokens** to comply with the TTT rule. (The cache state at position t depends only on tokens we've already produced predictions for — same legal status as TTT.)

**Hyperparameters.** α=0.1, window=512 (or full chunk, marginally worse). Full sweep in `docs/RESULTS.md` §1; α=0.3 (which worked at small scale) hurts at SOTA scale because it over-mixes.

**Expected magnitude.** Validated across three model strengths in the experiments here:
- 7.5 M / 400 steps: Δ −0.086 BPB at α=0.3 (model below bigram floor)
- 21 M / 5000 steps: Δ −0.0092 BPB at α=0.1
- 21 M / 10000 steps: Δ −0.0188 BPB at α=0.1 (slightly weaker base, more headroom)

**For the SOTA model (much stronger than 21 M):** projected lift **~0.001–0.003 nats/token**. Consistent with PR #2135's 0.0011 nats from a related n-gram add-at-eval mechanism.

**Implementation cost.** ~30 lines of eval-loop change. Zero artifact bytes. ~1 ms/chunk on H100.

**Risk.** Memory: at sp8192 a (V,V) running matrix is 256 MB per batch element at fp32. Real implementation needs a sparse top-K row representation (e.g., per-prev a hash of top-32 next-token counts). Solvable; needs to be benchmarked.

### Δ B — Static SB-trigram + KN-bigram-backoff bias at eval (Tier-2, validated)

**Premise.** Top-K (prev1, prev2) trigram contexts cover most of the high-mass next-token mass. PR #2135 already proved the eval-bias mechanism is worth 0.0011 nats with a token-only n-gram. A Stupid Backoff trigram with a Kneser–Ney bigram fallback is a strict superset.

**Mechanism.**
- Build offline: top-K (prev1, prev2) contexts (K=16384 covers ~78% of seen contexts in the experiments here; tune K for the sp8192 corpus). Store conditional log-prob row per context.
- Modified Kneser–Ney bigram (D=0.75) for fallback, multiplied by 0.4 weight (Stupid Backoff scoring).
- At eval: `logits[t] += α × log_score_SB[(ids[t-1], ids[t])]`.

**Hyperparameters.** α=0.05 (validated at 21 M; smaller α than the cache because the static prior is more confident). K depends on artifact budget — at sp8192 with int4 packing, ~16 MB of artifact slice can hold K ≈ 8 K with full V=8192 rows, or much larger K with sparser rows.

**Expected magnitude.**
- 21 M / 5000 steps standalone: Δ −0.0025 BPB
- 21 M / 5000 steps stacked on cache: Δ −0.0010 BPB (40% additivity with the cache)

**For the SOTA model:** the model has already learned a large fraction of trigram structure; the static bias contributes incrementally. Expected lift **~0.0005–0.0015 nats** stacked on Δ A.

**Implementation cost.** ~50 lines of eval-loop change + ~16 MB artifact slice (depending on quantization). Build script: `pocs/build_bigram_kn.py`.

**Risk.** Eats artifact budget. Trigram tail is heavy — the smoothing parameters (KN D, SB backoff weight 0.4) are corpus-specific; would need re-tuning on sp8192.

### Δ C (optional, not validated) — Calibration set diversification

**Premise.** PR #2135 showed GPTQ calibration set is a hidden hyperparameter. Currently it's drawn from a single AR self-generated stream; the resulting Hessians underrepresent rare-token contexts that dominate the tail of val_bpb.

**Mechanism.** Stratified calibration — 32 batches drawn proportionally from {short docs, long docs, code-like, prose, low-frequency-token-heavy} buckets, classified by a 1-pass entropy/length heuristic on training shards. Same 32-batch budget, no extra wallclock.

**Expected magnitude.** Speculative; 0.0005–0.0015 nats.

**Risk.** Stratification adds bookkeeping; if the heuristic correlates with val distribution it's a covert leak — keep the classifier deterministic and trained-data-only.

---

## 3 · Build / verification plan

1. **Branch off PR #2135** (current SOTA), reproduce 1.0565 ± 0.001 over 3 seeds. If you can't reproduce, stop and debug — do not stack on top of an unreproducible base.
2. **Land Δ A alone** (the cache), 3-seed mean, p-test vs reproduced baseline. Ship if p<0.01 and Δ ≥ 0.001 nats.
3. **Stack Δ B onto A** (the static trigram bias), same protocol.
4. **Defer Δ C** unless A+B undershoots target; bring forward only if the spec gap to ≤1.0515 isn't closed.

### Hard constraints to assert in CI
- Artifact ≤ 16,000,000 bytes (decimal, not 16 MiB).
- Train wallclock ≤ 600 s on 8×H100 SXM (incl. GPTQ hessian collection, excl. compression I/O).
- Eval wallclock ≤ 600 s (TTT budget ≤ 480 s, eval+forward ≤ 120 s).
- No validation-set access during training. No training-data access during eval.
- TTT and cache only on already-scored chunks. Add an explicit assertion in the eval loop.
- val_bpb computed on original UTF-8 bytes (CaseOps sidecar applied).

### Statistical bar
- 3 seeds ({42, 314, 1234}) at minimum, ideally 5.
- Welch's t-test vs the reproduced PR #2135 baseline; report mean, std, and p.
- Submission must show ≥ 0.005 nats improvement at p<0.01, per challenge rules.

---

## 4 · What I'd explicitly *not* try (based on the experiments here)

- **Bigram-residual training as a CE bias added during training.** Hurts at scale; the model learns to rely on the bias rather than improve on it. Validated negative.
- **Token-class loss reweighting (top-32 weight 0.5).** No signal in our experiments. A more careful version (per-frequency-bin weights, dynamic per-step) might still help, but this exact form did not.
- **Lookahead t+2 auxiliary head with same-width aux head.** Doubles wallclock, no signal at the scale tested.
- **Standalone trigram-residual training.** Sparse top-K coverage means most positions get zero bias — strictly worse than dense bigram. Don't ship without dense bigram fallback.

## 5 · Open questions before coding starts

1. **In-context cache at sp8192 memory cost.** (V,V) at fp32 = 256 MB per batch element. Need sparse representation. Microbench before claiming Tier-1 portability.
2. **CaseOps + cache correctness.** The cache uses raw token ids; CaseOps operator tokens (TITLE/ALLCAPS/etc.) need to be excluded or specially handled to not pollute the bigram counts.
3. **TTT + cache stacking.** Both use chunk-local information. Worth a small ablation to confirm they're not redundant.
4. **Trigram artifact budget at sp8192.** sp8192 trigram is ~64× the size of sp1024. Tighter top-K and better packing required.

If those four are green, the spec above has a credible path to **1.050–1.055** val_bpb at the next leaderboard PR. If any are red, descope to Δ A only, which still has signs-of-life for ~1.054.
