import torch
from cpt_jepa.score_v2 import crossfit,score_v2
from types import SimpleNamespace
torch.manual_seed(33)
for nf,nr in [(16,32),(24,48),(20,32)]:
 x=torch.randn(nf+nr,11,128,requires_grad=True)
 a=crossfit(x,nf)
 ix=torch.cat([torch.arange(nf).roll(nf//2),torch.arange(nf,nf+nr).roll(nr//2)])
 torch.testing.assert_close(a,crossfit(x[ix],nf))
 g=torch.autograd.grad(a,x)[0]
 assert torch.isfinite(g).all() and (g.square().sum((1,2))>0).all()
 h=SimpleNamespace(rank_weight=1.,match=.1,recover=.05,ce=.05,margin=.02,retain_weight=10,retain_logit_weight=.2)
 l,terms=score_v2(x,x[nf:].detach(),nf,torch.randn(3,40,128)*.01,torch.zeros(3,40),(0,),torch.randint(1,40,(nr,)),h)
 l.backward()
 assert torch.isfinite(x.grad).all()
 print(nf,nr,terms)
noise=torch.randn(48,11,256)
signal=noise.clone();signal[:16,:,:128]+=3
assert crossfit(signal,16)>crossfit(noise,16)
print('verified')
