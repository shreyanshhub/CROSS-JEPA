from .scar_reuse import *
from .frozen_cache import Reference
from .train import plan
from cpt_jepa.benchmark_runtime import load_benchmark
from tempfile import TemporaryDirectory
from types import SimpleNamespace
torch.set_num_threads(2)
with TemporaryDirectory() as temp:
    ref=Reference(False,6,True);ref.directory=Path(temp)
    x=torch.randn(3,3,8,8);bank=SimpleNamespace(masks={0:([torch.tensor([3])],[torch.tensor([8])])})
    def run():return ref.get(x,bank,0,lambda:torch.randn(3,2,4))
    a=run();assert torch.equal(a,run())
    x[0,0,1,1]+=1;run();bank.masks[0][0][0][0]+=1;run()
    assert ref.hits==1 and ref.misses==3
    print('Identical hit, pixel and mask misses passed')
    root=Path(temp);(root/'cache-calibration').mkdir()
    ids=list(range(128));y=np.arange(128)%16;x=np.random.default_rng(99).normal(size=(128,3,5)).astype('float32')
    for j in range(0,len(ids),16):
        np.savez(root/'cache-calibration'/f'{j:06d}.npz',features=x[j:j+16],ids=ids[j:j+16],checkpoint_sha256=PRISTINE_HASH)
    def stats(b,k):
        z=torch.tensor(x[y==k,b]);return z.mean(0),torch.linalg.pinv(shrunk_correlation(torch.cov(z.T)),hermitian=True)
    m,p=[torch.stack([torch.stack([stats(b,k)[i] for k in range(16)]) for b in range(3)]) for i in (0,1)]
    torch.save(dict(means=m[:,1:],precision=p[:,1:],ids=ids,forget_ids=np.asarray(ids)[y==0].tolist(),source_sha256=PRISTINE_HASH),root/'scar-statistics.pth.tar')
    for c in [1,7,15]:
        r=derive(root,ids,y,c,'cpu')
        for b in range(3):
            keep=np.arange(16)!=c
            winner=mahalanobis(torch.tensor(x[y==c,b]),m[b,keep],p[b,keep]).argmin(1)
            for name,z in [('means',m),('precision',p)]:
                assert torch.equal(r[name][b][r['assignments'][b]],z[b,keep][winner])
    print('SCAR matched full recomputation')
for d in plan['classes']:
    ds,_,protocol=load_benchmark(d);ids=protocol['splits']['calibration']
    root=Path('/base/artifacts/whole_source')/d
    base=torch.load(root/'scar-statistics.pth.tar',map_location='cpu',weights_only=False,mmap=True)
    y=np.array(ds.targets)[ids]
    for c in list(plan['classes'][d])[1:]:select_classes(base,y,int(c),ids)
    x,labels=subset(root,ids,y,int(list(plan['classes'][d])[1]))
    print(d,'verified manifest, row consistency and calibration subset',len(x))
