"""Disk-backed activation shards and deterministic patch masks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CacheRecord:
    image_id: str
    class_id: int
    mask_id: int
    shard: str
    row: int


def deterministic_masks(
    image_id: str,
    num_patches: int,
    num_masks: int,
    context_fraction: float = 0.6,
    base_seed: int = 0,
) -> list[dict[str, list[int] | int]]:
    """Create masks stable across processes and Python hash randomization."""
    if not 0 < context_fraction < 1:
        raise ValueError("context_fraction must lie strictly between zero and one")
    n_context = max(1, min(num_patches - 1, round(num_patches * context_fraction)))
    result = []
    for mask_id in range(num_masks):
        payload = f"{base_seed}:{image_id}:{mask_id}".encode()
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
        order = np.random.default_rng(seed).permutation(num_patches)
        result.append({
            "mask_id": mask_id,
            "context": np.sort(order[:n_context]).tolist(),
            "target": np.sort(order[n_context:]).tolist(),
        })
    return result


class ShardedActivationWriter:
    """Append fixed-schema arrays to compressed shards without retaining GPU tensors."""

    def __init__(self, root: str | Path, shard_size: int = 256):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self._rows: list[dict[str, np.ndarray]] = []
        self._metadata: list[tuple[str, int, int]] = []
        self._records: list[CacheRecord] = []
        self._shard_index = 0

    def append(self, image_id: str, class_id: int, mask_id: int, **arrays: np.ndarray) -> None:
        if not arrays:
            raise ValueError("at least one activation array is required")
        self._rows.append({key: np.asarray(value) for key, value in arrays.items()})
        self._metadata.append((image_id, class_id, mask_id))
        if len(self._rows) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self._rows:
            return
        keys = set(self._rows[0])
        if any(set(row) != keys for row in self._rows):
            raise ValueError("all rows in a shard must have the same schema")
        shard_name = f"shard-{self._shard_index:06d}.npz"
        output = {key: np.stack([row[key] for row in self._rows]) for key in sorted(keys)}
        np.savez_compressed(self.root / shard_name, **output)
        for row, (image_id, class_id, mask_id) in enumerate(self._metadata):
            self._records.append(CacheRecord(image_id, class_id, mask_id, shard_name, row))
        self._rows.clear()
        self._metadata.clear()
        self._shard_index += 1

    def close(self) -> Path:
        self.flush()
        index_path = self.root / "index.jsonl"
        with index_path.open("w", encoding="utf-8") as handle:
            for record in self._records:
                handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        return index_path


def assert_disjoint_ids(*splits: list[str]) -> None:
    seen: set[str] = set()
    for index, split in enumerate(splits):
        overlap = seen.intersection(split)
        if overlap:
            raise ValueError(f"data leakage into split {index}: {sorted(overlap)[:5]}")
        seen.update(split)
