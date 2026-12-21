"""Compatibility layer for the pinned official Meta I-JEPA implementation."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class CheckpointInfo:
    path: str
    sha256: str
    size_bytes: int
    keys: list[str]


def sha256_file(path: str | Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_info(path: str | Path) -> CheckpointInfo:
    checkpoint_path = Path(path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    keys = sorted(checkpoint) if isinstance(checkpoint, dict) else [type(checkpoint).__name__]
    return CheckpointInfo(
        path=str(checkpoint_path.resolve()),
        sha256=sha256_file(checkpoint_path),
        size_bytes=checkpoint_path.stat().st_size,
        keys=keys,
    )


class IJepaAdapter:
    """Load official components and expose named candidate linear modules."""

    def __init__(self, upstream_root: str | Path = "third_party/ijepa"):
        self.upstream_root = Path(upstream_root).resolve()
        if not (self.upstream_root / "src/models/vision_transformer.py").exists():
            raise FileNotFoundError("official I-JEPA submodule is not initialized")
        if str(self.upstream_root) not in sys.path:
            sys.path.insert(0, str(self.upstream_root))

    def build(self, model_name: str, crop_size: int, patch_size: int, pred_depth: int, pred_emb_dim: int):
        from src.helper import init_model
        return init_model(
            device=torch.device("cpu"), model_name=model_name, crop_size=crop_size,
            patch_size=patch_size, pred_depth=pred_depth, pred_emb_dim=pred_emb_dim,
        )

    @staticmethod
    def candidate_modules(model: torch.nn.Module) -> dict[str, torch.nn.Linear]:
        candidates = {}
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and name.endswith(("attn.proj", "mlp.fc2")):
                candidates[name] = module
        return candidates

    @staticmethod
    def load_components(checkpoint_path: str | Path, encoder, predictor, target_encoder) -> dict[str, object]:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        required = {"encoder", "predictor", "target_encoder"}
        missing = required.difference(checkpoint)
        if missing:
            raise KeyError(f"checkpoint missing required components: {sorted(missing)}")
        messages = {
            "encoder": str(encoder.load_state_dict(_strip_distributed_prefix(checkpoint["encoder"]), strict=True)),
            "predictor": str(predictor.load_state_dict(_strip_distributed_prefix(checkpoint["predictor"]), strict=True)),
            "target_encoder": str(target_encoder.load_state_dict(
                _strip_distributed_prefix(checkpoint["target_encoder"]), strict=True,
            )),
        }
        return messages


def _strip_distributed_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize official DDP checkpoints without mutating the source mapping."""
    if state_dict and all(key.startswith("module.") for key in state_dict):
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    return state_dict


def verify_official_checkpoint(
    checkpoint_path: str | Path,
    upstream_root: str | Path = "third_party/ijepa",
) -> dict[str, object]:
    adapter = IJepaAdapter(upstream_root)
    encoder, predictor = adapter.build(
        model_name="vit_huge", crop_size=224, patch_size=14,
        pred_depth=12, pred_emb_dim=384,
    )
    target_encoder = copy.deepcopy(encoder)
    messages = adapter.load_components(checkpoint_path, encoder, predictor, target_encoder)
    candidates = adapter.candidate_modules(encoder)
    return {
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "load_messages": messages,
        "encoder_candidate_count": len(candidates),
        "encoder_candidate_names": sorted(candidates),
        "predictor_candidate_count": len(adapter.candidate_modules(predictor)),
        "verified": all("All keys matched successfully" in message for message in messages.values()),
    }


def inspect_upstream(upstream_root: str | Path) -> dict[str, object]:
    root = Path(upstream_root)
    source = (root / "src/models/vision_transformer.py").read_text(encoding="utf-8")
    required_fragments = [
        "class VisionTransformer", "class VisionTransformerPredictor",
        "self.proj = nn.Linear(dim, dim)", "self.fc2 = nn.Linear",
        "def forward(self, x, masks=None)",
    ]
    missing = [fragment for fragment in required_fragments if fragment not in source]
    return {
        "upstream_root": str(root.resolve()),
        "commit": git_commit(root),
        "required_source_fragments": required_fragments,
        "missing_fragments": missing,
        "candidate_patterns": ["blocks.*.attn.proj", "blocks.*.mlp.fc2"],
        "compatible": not missing,
    }


def git_commit(root: str | Path = ".") -> str:
    """Resolve HEAD without requiring the git executable in the runtime image."""
    root = Path(root).resolve()
    dot_git = root / ".git"
    if dot_git.is_file():
        marker = dot_git.read_text(encoding="utf-8").strip()
        if not marker.startswith("gitdir: "):
            raise ValueError(f"unrecognized gitfile: {dot_git}")
        git_dir = (root / marker.removeprefix("gitdir: ")).resolve()
    else:
        git_dir = dot_git
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head
    ref = head.removeprefix("ref: ")
    loose = git_dir / ref
    if loose.exists():
        return loose.read_text(encoding="utf-8").strip()
    packed = git_dir / "packed-refs"
    if packed.exists():
        for line in packed.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith(("#", "^")):
                commit, candidate_ref = line.split(" ", 1)
                if candidate_ref == ref:
                    return commit
    raise FileNotFoundError(f"cannot resolve {ref} in {git_dir}")


def write_inventory(path: str | Path, inventory: dict[str, object]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
