"""Only publish complete paired comparisons. Unit of resampling is a class."""
from .worker import plan,key,lock,report,root
import json,csv
import numpy as np
def metrics(r):
    parts=r['branches'];assert set(parts)=={'context','target','predictor'}
    scores=[np.mean([b[h][m] for b in parts.values()]) for h in ['fresh','fixed','deployed'] for m in ['ERB','FA','RA']]
    for b in parts.values():
        for h in ['fresh','fixed','deployed']:
            a,z=100-b[h]['FA'],b[h]['RA']
            assert np.isclose(b[h]['ERB'],2*a*z/(a+z) if a+z else 0)
    assert np.isclose(scores[0],r['score'])
    assert np.isclose(r['drop'],max(b['before']['RA']-b['fresh']['RA'] for b in parts.values()))
    return scores
def paired(d,classes,methods,values,dest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    n=len(classes);assert n>=10
    draws=np.random.default_rng(plan['bootstrap_seed']).integers(n,size=(plan['replicates'],n))
    results={};fig,ax=plt.subplots(figsize=(8,4.5))
    for i,m in enumerate(methods):
        x=values[m];delta=values['cross'][:,0]-x[:,0]
        results[m]=dict(mean=x.mean(0).tolist(),sd=x.std(0,ddof=1).tolist(),cross_minus_method=float(delta.mean()),ci95=np.percentile(delta[draws].mean(1),[2.5,97.5]).tolist())
        ax.scatter(np.arange(n)+(i-2)*.09,x[:,0],label=m,marker='os^DX'[i])
    ax.set_xticks(np.arange(n),[plan['classes'][d][str(c)] for c in classes],rotation=35,ha='right')
    ax.set_ylabel('Fresh ERB (%)');ax.legend(ncol=5,fontsize=8);fig.tight_layout()
    fig.savefig(dest/(d+'-classes.pdf'));plt.close(fig)
    (dest/(d+'-paired.json')).write_text(json.dumps(results,indent=2))
def main():
    dest=root/'analysis';dest.mkdir(exist_ok=True,parents=True)
    cols=[h+'_'+m for h in ['fresh','fixed','deployed'] for m in ['ERB','FA','RA']]
    with (dest/'table1.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['dataset','method','config','n']+cols+['sd_'+k for k in cols])
        for d,labels in plan['classes'].items():
            values={};classes=list(map(int,list(labels)[1:]))
            for m in ['source']+plan['methods'][:9]:
                i=0 if m=='source' else lock(d,m)
                if i is None:continue
                if i<0:writer.writerow([d,m,'infeasible',0]);continue
                def get(c,s):
                    n=key(d,m,c,s,i,'locked');p=report(n,'holdout')
                    if not p.exists():return
                    r=json.loads(p.read_text())
                    assert r['name']==n and r['partition']=='holdout' and r['dataset']==d and r['request']==c
                    if m!='source':assert json.loads((root/'models'/n/'report.json').read_text())['checkpoint_sha256']==r['checkpoint_sha256']
                    return metrics(r)
                orig=[get(0,s) for s in ([0] if m=='source' else plan['original_seeds'])]
                if None not in orig:writer.writerow([d,m,i,len(orig),*np.mean(orig,0),*(np.std(orig,0,ddof=1) if len(orig)>1 else ['']*len(cols))])
                if m in plan['methods'][:5]:
                    x=[get(c,0) for c in classes]
                    if None not in x:values[m]=np.array(x)
            decisions={m:lock(d,m) for m in plan['methods'][:5]}
            if any(i is None for i in decisions.values()):continue
            eligible=[m for m,i in decisions.items() if i>=0]
            if 'cross' in eligible and len(eligible)>1 and set(values)==set(eligible):
                paired(d,classes,eligible,values,dest)
if __name__=='__main__':main()
