"""Sensitivity only. Original edits are unchanged, including training-time heads."""
from .eval import P,root,np,json,pr,metrics,save,BRANCHES,sys
from attack_jepa.evaluate import features
import fcntl
from .train import plan
def run(d,folder):
    r=json.loads((folder/'report.json').read_text())
    if r['method'] not in plan['methods'][:4]+plan['methods'][5:8]:return
    n=folder.name.removesuffix('-holdout')
    dest=root/'sensitivity'/n;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'report.json').exists():return
    with (dest/'lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if (dest/'report.json').exists():return
        print('fit',n,flush=True)
        src=root/'source'/d
        pr.PROTOCOL['C']=json.loads((src/'check.json').read_text())['grid']
        p=np.load(src/'probe.npz');h=np.load(src/'holdout.npz');w=np.load(src/'heads.npz')
        digest=r['checkpoint_sha256'];assert r['partition']=='holdout' and r['dataset']==d
        x=features(folder.parent/n/'cache-probe',p['ids'].tolist(),digest)
        v=features(folder/'cache-holdout',h['ids'].tolist(),digest)
        fit,_=pr.fitted_readouts(x,p['labels'],v,p['ids'].tolist(),digest,dest/'fit')
        rows={}
        for i,(b,model) in enumerate(zip(BRANCHES,fit)):
            z=(v[:,i]@w['weight'][i].T+w['bias'][i]).argmax(1)
            rows[b]=dict(fresh=metrics(h['labels'],model['fresh'],0),before=metrics(h['labels'],h['pred'][i],0),fixed=metrics(h['labels'],z,0),C=model['selected_C'],converged=model['converged'])
        save(dest/'report.json',dict(dataset=d,method=r['method'],seed=r['seed'],request=0,checkpoint_sha256=digest,grid=pr.PROTOCOL['C'],branches=rows))
        print('done',n,flush=True)
if __name__=='__main__':
    for d in plan['classes']:
        for f in sorted(P('/base/results/whole_classification').glob(d+'-whole-*-mainv2-holdout')):
            run(d,f)
