import numpy as np,json
from .probes import cache,D,Path
from cpt_jepa.benchmark_runtime import load_benchmark
for d in D:
    ds,_,pr=load_benchmark(d)
    dest=Path('review_run/source')/d
    h=np.load(dest/'heads.npz')
    for part in ['probe','validation','holdout']:
        x,ids=cache(d,part);assert ids==pr['splits'][part]
        pred=np.stack([(x[:,i]@w.T+b).argmax(1) for i,(w,b) in enumerate(zip(h['weight'],h['bias']))])
        np.savez(dest/(part+'.npz'),ids=ids,labels=np.asarray(ds.targets)[ids],pred=pred)
        print(d,part,x.shape,flush=True)
