"""Regularized minimum-change linear weight compilation."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EditSolution:
    delta_weight: torch.Tensor
    delta_bias: torch.Tensor | None
    rank: int
    solver: str
    objective_before: float
    objective_after: float


def _objective(
    delta: torch.Tensor,
    discrepancy: torch.Tensor,
    forget_inputs: torch.Tensor,
    retain_inputs: torch.Tensor,
    retain_lambda: float,
    ridge_gamma: float,
) -> torch.Tensor:
    fit = (delta @ forget_inputs - discrepancy).square().sum()
    preserve = retain_lambda * (delta @ retain_inputs).square().sum()
    minimum_change = ridge_gamma * delta.square().sum()
    return fit + preserve + minimum_change


def _direct_solve(system: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    chol, info = torch.linalg.cholesky_ex(system)
    if int(info.max()) == 0:
        return torch.cholesky_solve(rhs, chol)
    return torch.linalg.solve(system, rhs)


def _woodbury_solve(
    forget_inputs: torch.Tensor,
    retain_inputs: torch.Tensor,
    retain_lambda: float,
    ridge_gamma: float,
) -> torch.Tensor:
    """Return M^-1 H_F using a sample-space solve."""
    if ridge_gamma <= 0:
        raise ValueError("Woodbury requires ridge_gamma > 0")
    pieces = [forget_inputs]
    weights = [torch.ones(forget_inputs.shape[1], dtype=forget_inputs.dtype, device=forget_inputs.device)]
    if retain_lambda > 0 and retain_inputs.numel():
        pieces.append(retain_inputs)
        weights.append(torch.full(
            (retain_inputs.shape[1],), retain_lambda,
            dtype=forget_inputs.dtype, device=forget_inputs.device,
        ))
    u = torch.cat(pieces, dim=1)
    c_diag = torch.cat(weights)
    small = torch.diag(c_diag.reciprocal()) + (u.T @ u) / ridge_gamma
    rhs = (u.T @ forget_inputs) / ridge_gamma
    correction = _direct_solve(small, rhs)
    return forget_inputs / ridge_gamma - (u @ correction) / ridge_gamma


def truncate_update(delta: torch.Tensor, rank: int | None) -> tuple[torch.Tensor, int]:
    full_rank = int(torch.linalg.matrix_rank(delta))
    if rank is None or rank >= min(delta.shape):
        return delta, full_rank
    if rank < 1:
        raise ValueError("rank must be positive")
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    truncated = (u[:, :rank] * s[:rank]) @ vh[:rank]
    return truncated, min(rank, full_rank)


def compile_linear_edit(
    weight: torch.Tensor,
    forget_inputs: torch.Tensor,
    counterfactual_outputs: torch.Tensor,
    retain_inputs: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    retain_lambda: float = 1.0,
    ridge_gamma: float = 1e-3,
    edit_bias: bool = False,
    rank: int | None = None,
    solver: str = "auto",
) -> EditSolution:
    """Compile activation constraints into an existing ``nn.Linear``.

    Inputs use the equation-friendly layout ``[features, samples]`` and outputs
    are ``[out_features, samples]``. Computation is float64; the returned update
    is cast back to the original weight dtype/device.
    """
    if retain_lambda < 0 or ridge_gamma < 0:
        raise ValueError("regularization coefficients must be nonnegative")
    original_dtype, original_device = weight.dtype, weight.device
    w = weight.detach().double()
    hf = forget_inputs.detach().double()
    hr = retain_inputs.detach().double()
    y_cf = counterfactual_outputs.detach().double()
    if hf.shape[0] != w.shape[1] or hr.shape[0] != w.shape[1]:
        raise ValueError("input feature dimension does not match weight")
    if y_cf.shape != (w.shape[0], hf.shape[1]):
        raise ValueError("counterfactual output shape mismatch")
    current = w @ hf
    if bias is not None:
        current = current + bias.detach().double().unsqueeze(1)
    discrepancy = y_cf - current
    if edit_bias:
        hf = torch.cat([hf, torch.ones(1, hf.shape[1], dtype=hf.dtype, device=hf.device)])
        hr = torch.cat([hr, torch.ones(1, hr.shape[1], dtype=hr.dtype, device=hr.device)])
    d = hf.shape[0]
    sample_count = hf.shape[1] + (hr.shape[1] if retain_lambda > 0 else 0)
    chosen = solver
    if chosen == "auto":
        chosen = "woodbury" if ridge_gamma > 0 and sample_count < d else "cholesky"
    if chosen == "woodbury":
        solved = _woodbury_solve(hf, hr, retain_lambda, ridge_gamma)
    elif chosen in {"cholesky", "direct"}:
        eye = torch.eye(d, dtype=hf.dtype, device=hf.device)
        system = hf @ hf.T + retain_lambda * (hr @ hr.T) + ridge_gamma * eye
        solved = _direct_solve(system, hf)
    else:
        raise ValueError(f"unknown solver: {solver}")
    delta = discrepancy @ solved.T
    delta, actual_rank = truncate_update(delta, rank)
    before = _objective(torch.zeros_like(delta), discrepancy, hf, hr, retain_lambda, ridge_gamma)
    after = _objective(delta, discrepancy, hf, hr, retain_lambda, ridge_gamma)
    delta_bias = delta[:, -1] if edit_bias else None
    delta_weight = delta[:, :-1] if edit_bias else delta
    return EditSolution(
        delta_weight=delta_weight.to(device=original_device, dtype=original_dtype),
        delta_bias=None if delta_bias is None else delta_bias.to(device=original_device, dtype=original_dtype),
        rank=actual_rank,
        solver=chosen,
        objective_before=float(before),
        objective_after=float(after),
    )


def merge_edit(
    weight: torch.Tensor,
    solution: EditSolution,
    bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    merged_weight = weight.detach().clone() + solution.delta_weight
    merged_bias = None if bias is None else bias.detach().clone()
    if solution.delta_bias is not None:
        merged_bias = solution.delta_bias.clone() if merged_bias is None else merged_bias + solution.delta_bias
    return merged_weight, merged_bias
