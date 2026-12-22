"""Binary LEACE on each frozen feature, trained on calibration alone."""
import numpy as np
from .probes import cache,PRISTINE_HASH
from .eval import metrics,save,pr,root,sys,P,json,load_benchmark,BRANCHES
from attack_jepa.evaluate import features,run
from argparse import Namespace
def direction(x,y):
    # For one attribute the whitened projection has rank one.
    mu=x.mean(0,dtype=np.float64)
    g=x[y].mean(0,dtype=np.float64)-x[~y].mean(0,dtype=np.float64)
    cov=np.cov(x,rowvar=False)
    a=np.linalg.pinv(cov,hermitian=True,rcond=1e-10)@g
    if not a@g>0:raise ValueError('degenerate calibration contrast')
    return mu,g,a/(a@g)
def main(d):
    dest=root/'leace'/d;dest.mkdir(exist_ok=True,parents=True)
    src=root/'source'/d
    pr.PROTOCOL['C']=json.loads((src/'check.json').read_text())['grid']
    ds,_,protocol=load_benchmark(d);ids=protocol['splits']['calibration']
    labels=np.asarray(ds.targets)
    x=features(P('/base/artifacts/whole_source')/d/'cache-calibration',ids,PRISTINE_HASH)
    maps=[direction(x[:,i],labels[ids]==0) for i in range(3)]
    del x
    def transform(part):
        x,k=cache(d,part);assert k==protocol['splits'][part]
        for i,(mu,g,a) in enumerate(maps):
            x[:,i]-=((x[:,i]-mu)@a)[:,None]*g
        folder=dest/('cache-'+part);folder.mkdir(exist_ok=True)
        np.savez(folder/'block.npz',features=x,ids=k,checkpoint_sha256=PRISTINE_HASH)
        return x,k
    x,k=transform('probe');v,j=transform('holdout')
    fit,_=pr.fitted_readouts(x,labels[k],v,k,PRISTINE_HASH,dest/'fit')
    h=np.load(src/'heads.npz');p=np.load(src/'holdout.npz')
    rows={}
    for i,(branch,f) in enumerate(zip(BRANCHES,fit)):
        z=(v[:,i]@h['weight'][i].T+h['bias'][i]).argmax(1)
        rows[branch]=dict(fresh=metrics(labels[j],f['fresh'],0),before=metrics(labels[j],p['pred'][i],0),fixed=metrics(labels[j],z,0),C=f['selected_C'],converged=f['converged'])
    save(dest/'report.json',dict(dataset=d,request=0,checkpoint_sha256=PRISTINE_HASH,branches=rows,encoder_updated=False,grid=pr.PROTOCOL['C']))
    run(Namespace(dataset=d,method='leace',seed=0,probe=dest/'cache-probe',holdout=dest/'cache-holdout',receipt=dest/'report.json',output=dest/'nonlinear'))
    for part in ['probe','holdout']:(dest/('cache-'+part)/'block.npz').unlink()
if __name__=='__main__':main(sys.argv[1])
