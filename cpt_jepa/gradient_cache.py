"""Two-pass feature-gradient caching for deterministic, sample-independent encoders."""
from contextlib import nullcontext

import torch


def cached_profile_backward(profile_fn,images,objective,microbatch,context_factory=nullcontext,objective_parameters=(),with_offsets=False):
    """Accumulate exact encoder gradients while retaining one microbatch graph.

    The objective returns (scalar loss, metadata). It may couple every example,
    including differentiable kernel solves. Encoder/predictor must use eval mode
    and no batch-dependent layers; images and masks must be identical in both
    passes. Pass any trainable head parameters in objective_parameters to collect
    their gradients too. The caller zeroes gradients and steps the optimizer.
    """
    def evaluate(chunk,offset):return profile_fn(chunk,offset) if with_offsets else profile_fn(chunk)
    cached=[];offset=0
    with torch.no_grad():
        for chunk in images.split(microbatch):
            with context_factory():cached.append(evaluate(chunk,offset).float())
            offset+=len(chunk)
    values=torch.cat(cached).detach().requires_grad_()
    loss,metadata=objective(values)
    parameters=tuple(objective_parameters)
    derivatives=torch.autograd.grad(loss,(values,)+parameters)
    gradient=derivatives[0].detach()
    if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
        raise RuntimeError('Nonfinite cached objective or feature gradient')
    for parameter,derivative in zip(parameters,derivatives[1:]):
        if not torch.isfinite(derivative).all():raise RuntimeError('Nonfinite cached head gradient')
        if parameter.grad is None:parameter.grad=derivative.detach()
        else:parameter.grad.add_(derivative.detach())
    offset=0
    for chunk in images.split(microbatch):
        with context_factory():recomputed=evaluate(chunk,offset).float()
        torch.autograd.backward(recomputed,gradient[offset:offset+len(chunk)])
        offset+=len(chunk)
    return loss.detach(),metadata
