"""Content-addressed identities and deterministic, independent sampling keys."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sample_seed(seed: int, epoch: int, sample_index: int, rank: int = 0, stream: str = 'sampling', variant: str = '') -> int:
    """Independent 128-bit keyed RNG input, stable across process/worker scheduling.

    Use a separately named stream for each augmentation or stochastic decision.
    Save the full tuple and the logical-update cursor on checkpoint/resume.
    """
    for value in (seed, epoch, sample_index, rank):
        if type(value) is not int or value < 0:
            raise ValueError('seed coordinates must be nonnegative integers')
    if not isinstance(stream, str) or not stream or not isinstance(variant, str):
        raise ValueError('invalid RNG stream')
    return int(digest(['v6-rng-v1', seed, epoch, sample_index, rank, stream, variant])[:32], 16)
