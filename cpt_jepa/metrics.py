from __future__ import annotations

import torch
import torch.nn.functional as F


def mean_cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(F.cosine_similarity(x.double(), y.double(), dim=-1).mean())


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Biased linear CKA after feature centering."""
    x = x.double() - x.double().mean(dim=0, keepdim=True)
    y = y.double() - y.double().mean(dim=0, keepdim=True)
    cross = (x.T @ y).square().sum()
    denom = torch.sqrt((x.T @ x).square().sum() * (y.T @ y).square().sum())
    return float(cross / denom.clamp_min(torch.finfo(torch.float64).tiny))


def mask_consistency(success_by_example_mask: torch.Tensor, threshold: float = 0.5) -> float:
    """Fraction of examples that meet the forgetting criterion on all unseen masks."""
    if success_by_example_mask.ndim != 2:
        raise ValueError("expected [examples, masks]")
    return float((success_by_example_mask >= threshold).all(dim=1).float().mean())


def relative_weight_norm(delta: torch.Tensor, weight: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(delta.double()) / torch.linalg.vector_norm(weight.double()))
