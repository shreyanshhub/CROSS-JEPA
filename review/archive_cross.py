"""Repeat the archived CROSS-JEPA probe comparison under the wider grid."""
from .eval import *
from cpt_jepa.whole_classification import embeddings
import shutil
def main(d,s):
    n=d+'-rank-s'+str(s);base=P('/archive/results/v2')/n
    dest=root/'sensitivity'/n
    if (dest/'report.json').exists():return
    dest.mkdir(exist_ok=True,parents=True)
    ds,_,p=load_benchmark(d);split=p['splits'];src=root/'source'/d
    pr.PROTOCOL['C']=json.loads((src/'check.json').read_text())['grid']
    model,digest=frozen(str(base/'whole-jepa.pth.tar'))
    assert digest==json.loads((base/'report.json').read_text())['checkpoint_sha256']
    bank=MaskBank(families=(0,1))
    def get(k):return embeddings(model,ds,split[k],dest/('cache-'+k),digest,bank)
    x=get('probe');v=get('holdout')
    h=np.load(src/'holdout.npz');w=np.load(src/'heads.npz')
    assert list(h['ids'])==split['holdout']
    fit,_=pr.fitted_readouts(x,np.asarray(ds.targets)[split['probe']],v,split['probe'],digest,dest/'fit')
    rows={}
    for i,(b,f) in enumerate(zip(BRANCHES,fit)):
        z=(v[:,i]@w['weight'][i].T+w['bias'][i]).argmax(1)
        rows[b]=dict(fresh=metrics(h['labels'],f['fresh'],0),fixed=metrics(h['labels'],z,0),before=metrics(h['labels'],h['pred'][i],0),C=f['selected_C'],converged=f['converged'])
    save(dest/'report.json',dict(dataset=d,method='cross',seed=s,request=0,checkpoint_sha256=digest,grid=pr.PROTOCOL['C'],branches=rows))
    for k in ['probe','holdout']:shutil.rmtree(dest/('cache-'+k))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
