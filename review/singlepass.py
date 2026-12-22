"""One encoder pass for separable objectives, retaining the full-batch head gradient."""
import torch

def independent_backward(profile_fn,images,objective,microbatch,context_factory,objective_parameters,with_offsets=True,check=False):
    # A row's feature derivative depends only on that row, teacher, masks and
    # fixed denominators. Keep the original loss function and denominators.
    params=tuple(objective_parameters)
    cached=[];grads=[]
    for start in range(0,len(images),microbatch):
        with context_factory():
            features=profile_fn(images[start:start+microbatch],start).float()
        values=features.detach()
        cached.append(values)
        x=values.requires_grad_(True)
        padded=torch.cat((x.new_zeros((start,*x.shape[1:])),x,x.new_zeros((len(images)-start-len(x),*x.shape[1:]))))
        local,_=objective(padded)
        gradient,=torch.autograd.grad(local,x)
        if check:grads.append(gradient)
        torch.autograd.backward(features,gradient)
    z=torch.cat(cached).detach().requires_grad_(True)
    loss,meta=objective(z)
    full,*head=torch.autograd.grad(loss,(z,)+params)
    if not torch.isfinite(loss) or not torch.isfinite(full).all():raise RuntimeError('Nonfinite objective')
    if check:
        torch.testing.assert_close(torch.cat(grads),full,atol=1e-7,rtol=1e-5)
        print('Verified independent feature gradients against full objective',flush=True)
    for p,g in zip(params,head):
        if not torch.isfinite(g).all():raise RuntimeError('Nonfinite head gradient')
        p.grad=g.detach() if p.grad is None else p.grad+g.detach()
    return loss.detach(),meta
