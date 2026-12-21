"""Conditional retained-donor transport.

Plans have total mass one. Use :func:`barycentric_targets` to row-normalize a
plan before applying the same weights to every retained activation space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TransportDiagnostics:
    entropy: float
    effective_donors: float
    average_cost: float
    collapse_rate: float
    counterfactual_distance: float | None = None


def normalized_squared_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise squared L2 distance after row normalization."""
    x_n = F.normalize(x.double(), dim=-1)
    y_n = F.normalize(y.double(), dim=-1)
    return (2.0 - 2.0 * (x_n @ y_n.T)).clamp_min_(0.0)


def conditional_cost(
    forget_context: torch.Tensor,
    retain_context: torch.Tensor,
    forget_position: torch.Tensor | None = None,
    retain_position: torch.Tensor | None = None,
    eta: float = 0.0,
    forget_structure: torch.Tensor | None = None,
    retain_structure: torch.Tensor | None = None,
    xi: float = 0.0,
) -> torch.Tensor:
    cost = normalized_squared_distance(forget_context, retain_context)
    if eta:
        if forget_position is None or retain_position is None:
            raise ValueError("position features are required when eta is nonzero")
        cost = cost + eta * torch.cdist(forget_position.double(), retain_position.double()).square()
    if xi:
        if forget_structure is None or retain_structure is None:
            raise ValueError("structure features are required when xi is nonzero")
        cost = cost + xi * torch.cdist(forget_structure.double(), retain_structure.double()).square()
    return cost


def sinkhorn(
    cost: torch.Tensor,
    tau: float = 0.05,
    max_iter: int = 500,
    tolerance: float = 1e-6,
    top_k: int | None = None,
) -> torch.Tensor:
    """Balanced entropic OT in the log domain, optionally on a top-K graph.

    The forget marginal is uniform. Dense transport uses a uniform retain
    marginal. Sparse transport uses donor capacities proportional to graph
    degree; because every row has K edges, the uniform-edge plan proves this
    marginal is feasible even when the top-K graph is disconnected.
    """
    if cost.ndim != 2 or min(cost.shape) < 1:
        raise ValueError("cost must be a non-empty [n_forget, n_retain] matrix")
    if tau <= 0:
        raise ValueError("tau must be positive")
    c = cost.double()
    n_f, n_r = c.shape
    allowed = torch.ones_like(c, dtype=torch.bool)
    if top_k is not None and top_k < n_r:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        idx = torch.topk(c, k=top_k, dim=1, largest=False).indices
        allowed.zero_().scatter_(1, idx, True)
    active = allowed.any(dim=0)
    log_a = torch.full(
        (n_f,), -torch.log(torch.tensor(float(n_f), dtype=c.dtype, device=c.device)),
        dtype=c.dtype, device=c.device,
    )
    n_active = int(active.sum())
    log_b = torch.full((n_r,), -torch.inf, dtype=c.dtype, device=c.device)
    if top_k is not None and top_k < n_r:
        donor_capacity = allowed.sum(dim=0).double() / allowed.sum().double()
        log_b[active] = donor_capacity[active].log()
    else:
        log_b[active] = -torch.log(torch.tensor(float(n_active), dtype=c.dtype, device=c.device))
    log_k = -c / tau
    log_k = log_k.masked_fill(~allowed, -torch.inf)
    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    v[~active] = -torch.inf
    for iteration in range(max_iter):
        old_u = u
        u = log_a - torch.logsumexp(log_k + v.unsqueeze(0), dim=1)
        v_active = log_b[active] - torch.logsumexp(
            log_k[:, active] + u.unsqueeze(1), dim=0
        )
        v = torch.full_like(log_b, -torch.inf)
        v[active] = v_active
        if iteration % 10 == 0 and torch.max(torch.abs(u - old_u)) < tolerance:
            break
    plan = torch.exp(log_k + u.unsqueeze(1) + v.unsqueeze(0))
    if not torch.isfinite(plan).all():
        raise FloatingPointError("non-finite Sinkhorn plan")
    return plan.to(cost.dtype)


def donor_plan(
    cost: torch.Tensor,
    method: Literal["sinkhorn", "nearest", "uniform_neighbor", "global_mean", "random"] = "sinkhorn",
    *,
    tau: float = 0.05,
    top_k: int | None = None,
    max_iter: int = 500,
    tolerance: float = 1e-6,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    n_f, n_r = cost.shape
    plan = torch.zeros_like(cost)
    if method == "sinkhorn":
        return sinkhorn(cost, tau=tau, top_k=top_k, max_iter=max_iter, tolerance=tolerance)
    if method == "nearest":
        plan.scatter_(1, cost.argmin(dim=1, keepdim=True), 1.0 / n_f)
    elif method == "uniform_neighbor":
        k = min(top_k or min(32, n_r), n_r)
        idx = torch.topk(cost, k=k, dim=1, largest=False).indices
        plan.scatter_(1, idx, 1.0 / (n_f * k))
    elif method == "global_mean":
        plan.fill_(1.0 / (n_f * n_r))
    elif method == "random":
        idx = torch.randint(n_r, (n_f, 1), generator=generator, device=cost.device)
        plan.scatter_(1, idx, 1.0 / n_f)
    else:
        raise ValueError(f"unknown donor method: {method}")
    return plan


def mask_conditioned_plan(
    cost: torch.Tensor,
    forget_mask_ids: torch.Tensor,
    retain_mask_ids: torch.Tensor,
    *,
    method: Literal["sinkhorn", "nearest", "uniform_neighbor", "global_mean", "random"] = "sinkhorn",
    tau: float = 0.05,
    top_k: int | None = None,
    max_iter: int = 500,
    tolerance: float = 1e-6,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Build a block-diagonal plan so donors share the target mask identity.

    Each mask block receives equal total mass. Row normalization in
    :func:`barycentric_targets` then applies a coherent within-mask donor mixture.
    """
    forget_mask_ids = forget_mask_ids.to(device=cost.device)
    retain_mask_ids = retain_mask_ids.to(device=cost.device)
    if len(forget_mask_ids) != cost.shape[0] or len(retain_mask_ids) != cost.shape[1]:
        raise ValueError("mask ID lengths must match cost dimensions")
    groups = torch.unique(forget_mask_ids, sorted=True)
    if set(groups.tolist()) != set(torch.unique(retain_mask_ids).tolist()):
        raise ValueError("forget and retain mask groups must match")
    plan = torch.zeros_like(cost)
    for group in groups:
        forget_rows = torch.nonzero(forget_mask_ids == group, as_tuple=False).flatten()
        retain_rows = torch.nonzero(retain_mask_ids == group, as_tuple=False).flatten()
        block_cost = cost[forget_rows][:, retain_rows]
        block = donor_plan(
            block_cost, method=method, tau=tau, top_k=top_k,
            max_iter=max_iter, tolerance=tolerance, generator=generator,
        )
        plan[forget_rows.unsqueeze(1), retain_rows.unsqueeze(0)] = block / len(groups)
    return plan


def barycentric_targets(plan: torch.Tensor, retained_values: torch.Tensor) -> torch.Tensor:
    """Apply row-normalized donor weights to any retained activation matrix."""
    mass = plan.sum(dim=1, keepdim=True)
    if (mass <= 0).any():
        raise ValueError("every forget example must receive donor mass")
    weights = (plan / mass).to(device=retained_values.device, dtype=retained_values.dtype)
    return weights @ retained_values


def diagnostics(
    plan: torch.Tensor,
    cost: torch.Tensor,
    forget_target: torch.Tensor | None = None,
    counterfactual_target: torch.Tensor | None = None,
) -> TransportDiagnostics:
    row = plan / plan.sum(dim=1, keepdim=True).clamp_min(torch.finfo(plan.dtype).tiny)
    entropy_by_row = -(row * row.clamp_min(1e-30).log()).sum(dim=1)
    effective = entropy_by_row.exp().mean()
    collapse = (row.max(dim=1).values > 0.95).float().mean()
    distance = None
    if forget_target is not None and counterfactual_target is not None:
        distance = float(torch.linalg.vector_norm(forget_target - counterfactual_target, dim=-1).mean())
    return TransportDiagnostics(
        entropy=float(entropy_by_row.mean()),
        effective_donors=float(effective),
        average_cost=float((plan * cost).sum() / plan.sum()),
        collapse_rate=float(collapse),
        counterfactual_distance=distance,
    )
