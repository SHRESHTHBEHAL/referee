"""Flaw-kind split, made from registry metadata only (no task is generated).

Algorithm (fixed in the spec, section "Splits and the lock"):

1. Take the 12 kinds of the benchmark's controlled vocabulary, sorted.
2. Shuffle them with ``random.Random(int(sha256(seed).hexdigest(), 16))``.
3. The first 4 are held-out, the other 8 development.
4. If the held-out kinds cover fewer than 6 paired families, retry with the
   seed suffixed ``-b``, ``-c``, ... and record the suffix used.

Only paired families are assigned; unpaired ones are listed as excluded.
"""
from __future__ import annotations

import hashlib
import random
import string
from functools import lru_cache

from .tasks import list_families

SEED_STR = "referee-prereg-v1"
N_HELDOUT_KINDS = 4
MIN_HELDOUT_FAMILIES = 6


def all_kinds() -> list[str]:
    from shb.taxonomy import TrapType

    return sorted(t.value for t in TrapType)


def _shuffled(kinds: list[str], seed: str) -> list[str]:
    out = list(kinds)
    random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16)).shuffle(out)
    return out


@lru_cache(maxsize=None)
def _make_split(seed_str: str) -> tuple:
    fams = list_families()
    paired = [f for f in fams if f.paired]
    kinds = all_kinds()
    for suffix in [""] + [f"-{c}" for c in string.ascii_lowercase[1:]]:
        order = _shuffled(kinds, seed_str + suffix)
        held = sorted(order[:N_HELDOUT_KINDS])
        dev = sorted(order[N_HELDOUT_KINDS:])
        held_f = sorted(f.id for f in paired if f.flaw_kind in held)
        if len(held_f) >= MIN_HELDOUT_FAMILIES:
            dev_f = sorted(f.id for f in paired if f.flaw_kind in dev)
            per_kind = {k: sorted(f.id for f in paired if f.flaw_kind == k) for k in kinds}
            return (seed_str, suffix, tuple(dev), tuple(held), tuple(dev_f), tuple(held_f),
                    tuple(sorted(f.id for f in fams if not f.paired)),
                    tuple((k, tuple(v)) for k, v in per_kind.items()))
    raise RuntimeError("no seed suffix produced a valid split")


def make_split(seed_str: str = SEED_STR) -> dict:
    """``{"seed_str", "dev_kinds", "heldout_kinds", "dev_families", "heldout_families", ...}``."""
    s, suffix, dev, held, dev_f, held_f, excluded, per_kind = _make_split(seed_str)
    return {
        "seed_str": s,
        "suffix": suffix,
        "seed_used": s + suffix,
        "dev_kinds": list(dev),
        "heldout_kinds": list(held),
        "dev_families": list(dev_f),
        "heldout_families": list(held_f),
        "excluded_unpaired_families": list(excluded),
        "paired_families_by_kind": {k: list(v) for k, v in per_kind},
    }
