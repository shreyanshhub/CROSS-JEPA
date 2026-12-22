import json,sys
from pathlib import Path
import numpy as np
from cpt_jepa import probe_runtime as pr
from cpt_jepa.foundation_runtime import PRISTINE_HASH
D=['tinyimagenet','food101','sun397']
wide=[.0001,.001,.01,.1,1.,10.,100.]
def cache(d,part):
    folder=Path('/base/results/whole_classification')/(d+'-original'+('-holdout' if part=='holdout' else ''))
    paths=sorted((folder/('cache-'+part)).glob('*.npz'))
    data=[]; ids=[]
    for p in paths:
        z=np.load(p)
        assert z['checkpoint_sha256'].item()==PRISTINE_HASH
        ids.extend(z['ids'].tolist());data.append(z['features'])
    return np.concatenate(data),ids
def run(d):
    src=Path('/base/results/whole_classification')/(d+'-original')
    dest=Path('review_run/source')/d;dest.mkdir(exist_ok=True,parents=True)
    a,ids=cache(d,'probe')
    b,val=cache(d,'validation')
    protocol=json.load(open('/base/results/benchmark_protocol/'+d+'/protocol.json'))
    assert ids==protocol['splits']['probe'] and val==protocol['splits']['validation']
    manifest=json.load(open('/base/'+protocol['manifest']))
    rows=manifest if isinstance(manifest,list) else manifest['records']
    y=np.array([rows[i]['label'] for i in ids])
    vy=np.array([rows[i]['label'] for i in val])
    pr.PROTOCOL['C']=wide
    fits,_=pr.fitted_readouts(a,y,b,ids,PRISTINE_HASH,dest/'wide')
    old=np.load(src/'predictions.npz')
    assert list(old['ids'])==val
    out={}
    for name,f in zip(['context','target','predictor'],fits):
        def ra(pred):return float((pred[vy!=0]==vy[vy!=0]).mean()*100)
        out[name]=dict(old=ra(old[name+'_fresh']),wide=ra(f['fresh']),C=f['selected_C'],scores=f['selection_scores'],converged=f['converged'])
    use=sum(t['wide']-t['old'] for t in out.values())>1e-9
    out.update(use_wide=use,grid=wide if use else [.1,1.,10.],dataset=d)
    if use:np.savez_compressed(dest/'heads.npz',weight=np.stack([f['weight'] for f in fits]),bias=np.stack([f['bias'] for f in fits]),checkpoint_sha256=PRISTINE_HASH)
    (dest/'check.json').write_text(json.dumps(out,indent=2))
    print(out,flush=True)
if __name__=='__main__':run(sys.argv[1])
