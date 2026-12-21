"""Durable experiment ledger and atomic file-backed queue."""

from __future__ import annotations

import csv
import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

RESULT_COLUMNS = [
    "experiment_id", "timestamp", "git_commit", "dataset", "model", "checkpoint_hash",
    "forget_target", "seed", "method", "num_forget_calibration", "num_retain_calibration",
    "num_masks", "transport_K", "transport_tau", "lambda", "gamma", "edited_layers", "rank",
    "forget_accuracy", "retain_accuracy", "neighbor_accuracy", "linear_recovery", "mlp_recovery",
    "knn_recovery", "original_target_predictability", "counterfactual_target_predictability",
    "retain_predictability", "CKA", "MIA_if_valid", "runtime_seconds", "peak_vram",
    "relative_weight_norm", "checkpoint_path", "status",
]


@contextmanager
def _locked(path: Path) -> Iterator[object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        yield handle
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle, fcntl.LOCK_UN)


def completed_ids(results_path: str | Path) -> set[str]:
    path = Path(results_path)
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["experiment_id"] for row in csv.DictReader(handle) if row["status"] == "complete"}


def append_result(results_path: str | Path, row: dict[str, object]) -> None:
    unknown = set(row).difference(RESULT_COLUMNS)
    if unknown:
        raise KeyError(f"unknown RESULTS.csv fields: {sorted(unknown)}")
    path = Path(results_path)
    with _locked(path) as handle:
        existing = list(csv.DictReader(handle))
        experiment_id = str(row.get("experiment_id", ""))
        if any(item["experiment_id"] == experiment_id and item["status"] == "complete" for item in existing):
            raise ValueError(f"completed experiment already exists: {experiment_id}")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, lineterminator="\n").writeheader()
        normalized = {column: row.get(column, "") for column in RESULT_COLUMNS}
        normalized["timestamp"] = normalized["timestamp"] or datetime.now(timezone.utc).isoformat()
        csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, lineterminator="\n").writerow(normalized)


class FileQueue:
    def __init__(self, root: str | Path = "jobs"):
        self.root = Path(root)
        for state in ("pending", "running", "done", "failed"):
            (self.root / state).mkdir(parents=True, exist_ok=True)

    def submit(self, job: dict[str, object]) -> Path:
        experiment_id = str(job["experiment_id"])
        destination = self.root / "pending" / f"{experiment_id}.json"
        if any((self.root / state / destination.name).exists() for state in ("pending", "running", "done")):
            raise FileExistsError(f"job already exists: {experiment_id}")
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, destination)
        return destination

    def claim(self, worker: str) -> tuple[Path, dict[str, object]] | None:
        for pending in sorted((self.root / "pending").glob("*.json")):
            running = self.root / "running" / f"{pending.stem}.{worker}.json"
            try:
                os.replace(pending, running)
            except FileNotFoundError:
                continue
            return running, json.loads(running.read_text(encoding="utf-8"))
        return None

    def finish(self, running: Path, success: bool, receipt: dict[str, object]) -> Path:
        state = "done" if success else "failed"
        experiment_id = running.name.split(".")[0]
        destination = self.root / state / f"{experiment_id}.json"
        receipt_path = running.with_suffix(".receipt.tmp")
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(receipt_path, destination)
        running.unlink(missing_ok=True)
        return destination
