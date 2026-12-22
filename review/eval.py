"""Readout and spatial tests on frozen weights. Selection never reads holdout metrics."""
import sys,json
from pathlib import Path as P
import torch
import torch.nn.functional as F
import numpy as np
from .train import root,plan
from cpt_jepa.whole_classification import BRANCHES
from .prefetch import embeddings
from cpt_jepa.whole_jepa import prepare_inference_storage
from .strict_load import load_system
from cpt_jepa.benchmark_runtime import load_benchmark,clean_batch
from cpt_jepa.foundation_profiles import MaskBank
from cpt_jepa import probe_runtime as pr

def metrics(y,p,c):
    f=y==c
    assert f.any() and (~f).any()
    fa=100*float(np.mean(p[f]==c));ra=100*float(np.mean(p[~f]==y[~f]))
    return dict(FA=fa,RA=ra,ERB=2*(100-fa)*ra/(100-fa+ra) if fa<100 or ra>0 else 0.)
def save(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False));tmp.replace(p)
def frozen(ckpt):
    model,md=load_system(ckpt);model.requires_grad_(False);prepare_inference_storage(model)
    return model,md['checkpoint_sha256']

@torch.inference_mode()
def fidelity(model,ds,ids,c,original):
    src=model if original else frozen('original')[0]
    labels=np.asarray(ds.targets)[ids];ids=np.array(ids)
    selected=np.r_[ids[labels==c],np.random.default_rng(829).choice(ids[labels!=c],1000,replace=False)]
    bank=MaskBank(families=(0,1));results=[]
    for start in range(0,len(selected),12):
        batch=selected[start:start+12];x=clean_batch(ds,batch);n=len(x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ref=src.target_encoder(x);cur=model.target_encoder(x) if not original else ref
            scores=[]
            for family in (0,1):
                cx,tg=bank.get(family,n,x.device)
                pred=model.predictor(model.encoder(x,cx),cx,tg).float()
                for target in (ref,cur):
                    z=torch.cat([torch.gather(target,1,t.unsqueeze(2).expand(-1,-1,target.shape[2])) for t in tg]).float()
                    for metric in (F.cosine_similarity(pred,z,dim=-1),(pred-z).norm(dim=-1)/z.norm(dim=-1).clamp_min(1e-8)):
                        scores.append(metric.reshape(len(tg),n,-1).mean((0,2)))
            results.append(torch.stack(scores,1).reshape(n,2,4).mean(1).cpu().numpy())
    z=np.concatenate(results)
    keys=['source_cos','source_nl2','edited_cos','edited_nl2']
    return {name:dict(n=len(a),**dict(zip(keys,a.mean(0).tolist()))) for name,a in [('forget',z[:-1000]),('retain',z[-1000:])]}

@torch.inference_mode()
def hidden(model,ds,c,out,digest):
    pairs=[]
    for part in ['probe','holdout']:
        info=np.load(root/(part+'-boxes.npz'));ids=info['ids'];masks=info['masks'];labels=info['labels']
        assert np.array_equal(labels,np.asarray(ds.targets)[ids])
        batches=[]
        for j in range(0,len(ids),24):
            x=clean_batch(ds,ids[j:j+24]);m=torch.as_tensor(masks[j:j+24],device=x.device)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                scores=[]
                for k in range(3):
                    cx=[m[:,k,:16]];tg=[m[:,k,16:]]
                    scores.append(model.predictor(model.encoder(x,cx),cx,tg).mean(1))
                batches.append(torch.stack(scores,1).float().cpu().numpy())
        pairs.append((np.concatenate(batches),labels,ids))
    for k,(x,y,idx) in zip(['probe','holdout'],pairs):
        np.savez(out/('object-'+k+'.npz'),features=x,labels=y,ids=idx,checkpoint_sha256=digest)
def read_hidden(out,digest,c):
    pairs=[]
    for k in ['probe','holdout']:
        z=np.load(out/('object-'+k+'.npz'))
        assert z['checkpoint_sha256'].item()==digest
        pairs.append((z['features'],z['labels'],z['ids']))
    (tx,y,ids),(vx,vy,_)=pairs
    # Four examples in the smallest class. Stratification keeps every class in the fit.
    fits,_=pr.fitted_readouts(tx,y,vx,ids,digest,out/'object-fit')
    return {name:dict(**metrics(vy,f['fresh'],c),C=f['selected_C'],converged=f['converged']) for name,f in zip(['hidden','visible','background'],fits)}

def evaluate(n,d,c,part,spatial=False):
    torch.set_num_threads(4)
    original='-source-' in n
    modeldir=root/'models'/n;source=root/'source'/d
    out=root/'eval'/n/part;out.mkdir(parents=True,exist_ok=True)
    pr.PROTOCOL['C']=json.loads((source/'check.json').read_text())['grid']
    ds,_,p=load_benchmark(d);split=p['splits']
    assert ds.classes[c]==plan['classes'][d][str(c)]
    checkpoint='original' if original else str(modeldir/'whole-jepa.pth.tar')
    model,digest=frozen(checkpoint)
    if not original:assert digest==json.loads((modeldir/'report.json').read_text())['checkpoint_sha256']
    bank=MaskBank(families=(0,1))
    def features(k):
        return embeddings(model,ds,split[k],out/('cache-'+k),digest,bank)
    features("probe");features(part)
    state=dict(name=n,dataset=d,request=c,partition=part,checkpoint_sha256=digest,spatial=spatial)
    if spatial:
        assert part=='holdout'
        state['fidelity']=fidelity(model,ds,split[part],c,original)
        if d=='tinyimagenet':hidden(model,ds,c,out,digest)
    if part=='validation':
        from .reuse import retain
        try:retain(out)
        except OSError as exc:print('Optional cache skipped',exc)
    save(out/'features.json',state)
    if len(sys.argv)<7:finish(out/'features.json')

def finish(manifest):
    from attack_jepa.evaluate import features
    state=json.loads(manifest.read_text())
    n,d,c,part,digest,spatial=[state[k] for k in ['name','dataset','request','partition','checkpoint_sha256','spatial']]
    out=manifest.parent;modeldir=root/'models'/n;source=root/'source'/d
    assert out==root/'eval'/n/part
    pr.PROTOCOL['C']=json.loads((source/'check.json').read_text())['grid']
    ds,_,p=load_benchmark(d);split=p['splits']
    tx=features(out/'cache-probe',split['probe'],digest)
    vx=features(out/('cache-'+part),split[part],digest)
    labels=np.asarray(ds.targets);y=labels[split['probe']];vy=labels[split[part]]
    src=np.load(source/(part+'.npz'));assert list(src['ids'])==split[part] and np.array_equal(src['labels'],vy)
    head=np.load(source/'heads.npz')
    dep=np.load(modeldir/'deployed_heads.npz') if (modeldir/'deployed_heads.npz').exists() else head
    fits,info=pr.fitted_readouts(tx,y,vx,split['probe'],digest,out/'fitted')
    rows={}
    for i,(branch,f) in enumerate(zip(BRANCHES,fits)):
        def classify(h):return (vx[:,i]@h['weight'][i].T+h['bias'][i]).argmax(1)
        rows[branch]={k:metrics(vy,z,c) for k,z in [('before',src['pred'][i]),('fresh',f['fresh']),('fixed',classify(head)),('deployed',classify(dep))]}
        rows[branch].update(C=f['selected_C'],converged=f['converged'])
    report=dict(name=n,dataset=d,request=c,partition=part,checkpoint_sha256=digest,branches=rows,grid=pr.PROTOCOL['C'],
        score=float(np.mean([x['fresh']['ERB'] for x in rows.values()])),
        drop=max(x['before']['RA']-x['fresh']['RA'] for x in rows.values()))
    if spatial:
        assert part=='holdout'
        report['fidelity']=state['fidelity']
        # Retained-only multiclass transfer, without the requested label at fit or test.
        fit,sc,lr=pr.fit_probe(tx[y!=c,2],y[y!=c])
        report['retained_predictor']=dict(accuracy=100*float(lr.score(sc.transform(vx[vy!=c,2]),vy[vy!=c])),**fit)
        if d=='tinyimagenet':report['object']=read_hidden(out,digest,c)
    save(out/'report.json',report)
    if part=='validation':
        from .reuse import prune
        try:prune(out)
        except OSError as exc:print('Optional cache cleanup skipped',exc)
if __name__=='__main__' and sys.argv[1]=='finish':finish(P(sys.argv[2]))
elif __name__=='__main__':evaluate(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5]=='1')
