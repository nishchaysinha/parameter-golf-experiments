# Parameter Golf — experiments

Local experiments and proof-of-concepts toward [OpenAI's Parameter Golf challenge](https://github.com/openai/parameter-golf): train the best language model that fits in 16 MB and trains in 10 minutes on 8×H100, evaluated on FineWeb validation bits-per-byte.

I don't have an 8×H100 box. Everything here was built and tested on a single Apple Silicon Mac (M-series GPU via MLX) with the official `sp1024` FineWeb tokenizer + validation set. The goal wasn't to beat the leaderboard; it was to **find techniques that survive scale-up**, validated end-to-end with apples-to-apples ablations.

## TL;DR — what worked, what didn't

| Idea | Small POC (7.5 M) | At 21 M scale | Verdict for SOTA-track |
|---|---:|---:|---|
| **In-context bigram cache at eval** (chunk-local, reset at BOS) | Δ −0.07 BPB | Δ −0.009 BPB at α=0.1 | **Tier-1 — ship.** Zero artifact bytes; portable. |
| **Stupid Backoff trigram + KN bigram backoff bias at eval** | (bug initially; fixed) | Δ −0.0025 BPB at α=0.05 | **Tier-2 — stack on Tier-1, ~33 MB int8 → fits at int4.** |
| Bigram-residual training (CE over `logits + log_bigram[prev]`) | Δ −0.16 BPB at small | **Δ +0.07 BPB (regression) at scale** | **Drop.** Headline gain at small scale was *the prior itself*; trained model fights the bias at scale. |
| Token-class loss reweighting (top-32 ids weight 0.5) | flat | (not retested at scale; small was null) | **Drop.** |
| Lookahead t+2 auxiliary head | flat, 2× wallclock | not retested | **Drop.** |
| Unigram-residual training | −0.014 BPB only | not retested | **Drop.** |

Best Mac-side number reached: **val_bpb 1.5126** at 21 M params with cache + trigram add-ons (vs 1.0565 SOTA on 8×H100 + every trick).

For the *content* of these findings see [`docs/RESULTS.md`](docs/RESULTS.md). For the chronological narrative — including a real bug-find that retroactively invalidated one of my POC results — see [`docs/JOURNEY.md`](docs/JOURNEY.md).

## What's in this repo

```
parameter-golf-experiments/
├── README.md                 — this file
├── docs/
│   ├── JOURNEY.md            — chronological account of every experiment, in order
│   ├── RESULTS.md            — consolidated final numbers + analysis
│   ├── SOTA_SPEC.md          — proposed architecture/training spec for an actual leaderboard PR
│   └── DATA_OBSERVATIONS.md  — measured FineWeb sp1024 stats; what each implies
├── scripts/
│   ├── analyze_data.py       — token frequency, bytes/token, bigram concentration on 1 shard
│   └── analyze_data_big.py   — same on 8 shards + cross-shard stability + full bigram inventory
└── pocs/
    ├── lib/data.py           — shared shard loader + per-piece byte length table
    ├── train_mlx.py          — small POC trainer with mode switches (baseline / bigram_residual /
    │                           bigram_residual_wrong / bigram_residual_gated /
    │                           unigram_residual / trigram_residual / token_reweight / lookahead)
    │                           + eval-time cache toggle
    ├── train_full.py         — full-scale trainer: GQA, partial RoPE, RMSNorm, logit softcap,
    │                           LR schedule (warmup + flat + warmdown to MIN_LR_FRAC),
    │                           periodic val, ckpt save/load, eval-time cache + trigram add-ons
    ├── build_bigram.py       — per-prev Laplace-smoothed bigram log-prob table
    ├── build_bigram_kn.py    — modified Kneser–Ney bigram + sparse Stupid Backoff trigram
    ├── build_trigram.py      — sparse top-K trigram log-prob (early version; superseded)
    ├── pure_prior_eval.py    — eval the static priors as predictors (no model)
    ├── pure_prior_eval_v2.py — same, with KN bigram and SB trigram + KN backoff
    ├── run_pocs.sh           — initial 4-POC head-to-head orchestrator
    ├── run_suite.sh          — full 10-POC suite orchestrator (A1–E1)
    ├── run_full.sh           — 11L × 416d Phase 1+2 runner
    ├── final_run.sh          — locked-in 10K-step final training + 4-eval matrix
    ├── cache_sweep_full.sh   — α sweep on the trained baseline (eval-only)
    └── trigram_sweep_full.sh — trigram α sweep with/without cache (eval-only)
```

## Running it locally

You'll need an Apple Silicon Mac for native MLX (Metal) acceleration. CUDA boxes need a small port to PyTorch; the math is identical.

### Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install mlx numpy sentencepiece huggingface-hub tqdm
```

### Get the FineWeb sp1024 data

Use the official downloader from the [parameter-golf](https://github.com/openai/parameter-golf) repo:

```bash
git clone https://github.com/openai/parameter-golf.git
cd parameter-golf
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 16
```

For the experiments here, 8 shards is enough for the bigram artifact and 16–32 is enough for training. Full corpus is 195 shards (~36 GB); you only need that for the most data-saturated runs.

### Pointer the loader at the data

`pocs/lib/data.py` reads from these env vars (with sensible defaults pointing to a sibling `parameter-golf/data/datasets/fineweb10B_sp1024/` checkout):

```bash
export PG_DATA_ROOT=/path/to/parameter-golf/data/datasets/fineweb10B_sp1024
export PG_TOK_PATH=/path/to/parameter-golf/data/tokenizers/fineweb_1024_bpe.model
```

### Reproduce the headline experiments

```bash
# Build the bigram log-prob table (one-shot, ~10 s).
python pocs/build_bigram.py --shards 8

# 4-POC head-to-head (baseline vs bigram_residual vs token_reweight vs cache eval).
# ~25 minutes on M-series GPU.
./pocs/run_pocs.sh

# Full 10-POC suite (A1–E1: alpha sweep, window sweep, residual+cache stack,
# wrong-bigram control, unigram, lookahead, trigram, gated, scale preview).
# ~50 minutes.
./pocs/run_suite.sh

# Modified Kneser–Ney bigram + Stupid Backoff trigram (better engineered prior).
python pocs/build_bigram_kn.py --shards 8 --trigram-shards 8 --top-k 16384
python pocs/pure_prior_eval_v2.py

# 21 M-param scale-up: 11L × 416d × 8H/4KV, 5000 steps, ~2 h.
./pocs/run_full.sh

# Cache α sweep on the trained baseline (eval-only, ~6 min).
./pocs/cache_sweep_full.sh

# Trigram α sweep with/without cache (eval-only, ~6 min).
./pocs/trigram_sweep_full.sh
```

## Numerical context

For perspective on what each delta is worth:

- The leaderboard's per-PR win cadence is roughly **0.001–0.003 nats/token**.
- The challenge's "must beat by 0.005 nats" rule for a record submission corresponds to about **0.0072 BPB** on this tokenization.
- The ablations here measure deltas in BPB; multiply by `ln 2 × bytes_per_token ≈ 1.7` to convert to nats/token.

The two ideas that come out of these experiments — the in-context cache and the static-trigram bias at eval — together give about **0.0195 BPB at 21 M scale (sp1024)**. That's much larger than what a real SOTA submission would see (the model is far past my 21 M model and absorbs more of the prior's signal on its own), but the *direction is right* and both ideas survive scale-up qualitatively.

## License

MIT. The included scripts and architectures are derivative ideas from the public Parameter Golf leaderboard and `modded-nanogpt` lineage — see [`docs/RESULTS.md`](docs/RESULTS.md) for attribution to those public submissions.
