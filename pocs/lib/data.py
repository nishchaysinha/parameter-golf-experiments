"""Shared data utilities for POCs.

Loads sp1024 FineWeb shards (uint16 token ids with the canonical 1KB header).
Uses the same path layout as parameter-golf, so we read straight from the SSD
via the symlinks already in place.
"""
import glob
import os
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ.get(
    "PG_DATA_ROOT",
    "/Users/nishchaysinha/mLLM/parameter-golf/data/datasets/fineweb10B_sp1024",
))
TOKENIZER_PATH = Path(os.environ.get(
    "PG_TOK_PATH",
    "/Users/nishchaysinha/mLLM/parameter-golf/data/tokenizers/fineweb_1024_bpe.model",
))
VOCAB_SIZE = 1024
BOS_ID = 1


def shard_paths(split: str) -> list[Path]:
    pat = "fineweb_train_*.bin" if split == "train" else "fineweb_val_*.bin"
    return sorted(Path(p) for p in glob.glob(str(DATA_ROOT / pat)))


def load_shard(path: Path) -> np.ndarray:
    """Load a single shard. Format: 256 int32 header + uint16 token stream."""
    with open(path, "rb") as f:
        hdr = np.fromfile(f, dtype="<i4", count=256)
        if hdr.size != 256 or int(hdr[0]) != 20240520 or int(hdr[1]) != 1:
            raise ValueError(f"bad shard header: {path}")
        n = int(hdr[2])
        toks = np.fromfile(f, dtype="<u2", count=n, offset=0)
    return toks


def load_concat(split: str, max_shards: int | None = None) -> np.ndarray:
    paths = shard_paths(split)
    if max_shards is not None:
        paths = paths[:max_shards]
    if not paths:
        raise FileNotFoundError(f"no {split} shards under {DATA_ROOT}")
    return np.concatenate([load_shard(p) for p in paths])


def piece_byte_lengths():
    """Return (byte_len[V], has_leading_space[V], is_boundary[V]) used for BPB.

    Mirrors the convention in parameter-golf/train_gpt.py: the leading
    sentencepiece space marker U+2581 contributes a byte iff the previous
    token isn't a doc-boundary.
    """
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))
    V = sp.vocab_size()
    byte_len = np.zeros(V, dtype=np.int32)
    has_space = np.zeros(V, dtype=np.bool_)
    is_boundary = np.ones(V, dtype=np.bool_)
    for i in range(V):
        if sp.is_control(i) or sp.is_unknown(i):
            byte_len[i] = 0
            is_boundary[i] = True
            continue
        is_boundary[i] = False
        p = sp.id_to_piece(i)
        if p.startswith("▁"):
            has_space[i] = True
            byte_len[i] = len(p[1:].encode("utf-8")) + 1  # +1 for the implied space
        else:
            byte_len[i] = len(p.encode("utf-8"))
    # BOS-style ids stay boundary
    is_boundary[BOS_ID] = True
    return byte_len, has_space, is_boundary
