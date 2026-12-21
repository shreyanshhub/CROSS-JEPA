"""Primary before/after FA–RA evaluation, independent of masked attack batteries."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .benchmark_runtime import load_benchmark
from .classification_audit import accuracy,paired_delta
from .decouple_study import write_json
from .foundation_runtime import load_models,PRISTINE_HASH
from .state import append_result,completed_ids
from .strong_recovery_audit import selected_linear
from .upstream import sha256_file,git_commit


@torch.no_grad()
def embeddings(encoder,ds,ids,out,digest,batch_size=32):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);result=[];ordered=[]
    signature=hashlib.sha256(repr(ds.transform).encode()).hexdigest() if hasattr(ds,'transform') else 'legacy'
    for offset in range(0,len(ids),batch_size):
        selected=ids[offset:offset+batch_size];path=out/f'{offset:06d}.npz'
        if path.exists():
            z=np.load(path)
            if z['ids'].tolist()!=selected or z['checkpoint_sha256'].item()!=digest or z['transform'].item()!=signature:raise RuntimeError('Full-image cache provenance mismatch')
            result.append(z['features']);ordered.extend(selected);continue
        images=torch.stack([ds[int(i)][0] for i in selected]).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):x=encoder(images).mean(1).float().cpu().numpy()
        np.savez_compressed(path,features=x,ids=selected,checkpoint_sha256=digest,transform=signature);result.append(x);ordered.extend(selected)
        if offset%1024==0:print(f'full-image cache {offset+len(selected)}/{len(ids)}',flush=True)
    if ordered!=ids:raise RuntimeError('Embedding image order mismatch')
    return np.concatenate(result)


def run(args):
    out=Path('results/benchmark_classification')/args.name
    if (out/'report.json').exists():print((out/'report.json').read_text());return
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8);torch.manual_seed(0);started=time.perf_counter();source_commit=git_commit()
    ds,raw,protocol=load_benchmark(args.dataset);del raw;split=protocol['splits'];source_name=args.dataset+'-original'
    encoder,predictor,metadata=load_models(args.checkpoint);del predictor
    for p in encoder.parameters():p.requires_grad=False
    tx=embeddings(encoder,ds,split['probe'],out/'cache-probe',metadata['checkpoint_sha256'])
    vx=embeddings(encoder,ds,split[args.partition],out/f'cache-{args.partition}',metadata['checkpoint_sha256'])
    y=np.array(ds.targets)[split['probe']];vy=np.array(ds.targets)[split[args.partition]];neighbors=protocol['neighbor_classes']
    if not neighbors:
        if args.checkpoint!='original' or args.partition!='validation':raise RuntimeError('Source neighbors must be frozen before edited or holdout evaluation')
        means=np.stack([tx[y==k].mean(0) for k in sorted(set(y))]);means/=np.linalg.norm(means,axis=1,keepdims=True).clip(1e-12)
        neighbors=[int(k) for k in np.argsort(-(means@means[0])) if k!=0][:4]
        protocol['neighbor_classes']=neighbors;protocol['neighbor_selection']='Top four original-source probe centroid neighbors, frozen before unlearning'
        write_json(Path('results/benchmark_protocol')/args.dataset/'protocol.json',protocol)
    fresh,_,_=selected_linear(tx,y,vx,vy,neighbors);scaler=StandardScaler().fit(tx)
    classifier=LogisticRegression(C=fresh['selected_C'],max_iter=3000,random_state=0).fit(scaler.transform(tx),y)
    own_weight=classifier.coef_/scaler.scale_;own_bias=classifier.intercept_-own_weight@scaler.mean_
    fresh_pred=classifier.predict(scaler.transform(vx))
    np.savez_compressed(out/'fresh_head.npz',weight=own_weight,bias=own_bias,checkpoint_sha256=metadata['checkpoint_sha256'])
    if args.checkpoint=='original':
        source_weight,source_bias=own_weight,own_bias;before=fresh_pred
    else:
        source=Path('results/benchmark_classification')/source_name;head=np.load(source/'fresh_head.npz')
        if head['checkpoint_sha256'].item()!=PRISTINE_HASH:raise RuntimeError('Common source-head mismatch')
        source_weight,source_bias=head['weight'],head['bias'];saved=np.load(source/'predictions.npz')
        if args.partition!='validation':raise RuntimeError('Holdout requires a separately frozen source holdout receipt; never reuse validation predictions')
        if saved['ids'].tolist()!=split[args.partition]:raise RuntimeError('Before/after source IDs mismatch')
        before=saved['fresh']
    fixed_pred=(vx@source_weight.T+source_bias).argmax(1);deployed_pred=fixed_pred
    deployed_path=Path(metadata['checkpoint']).parent/'deployed_head.npz'
    if args.deployed_head:deployed_path=Path(args.deployed_head)
    if args.deployed_head or (args.checkpoint!='original' and deployed_path.exists()):
        head=np.load(deployed_path)
        if head['checkpoint_sha256'].item()!=metadata['checkpoint_sha256']:raise RuntimeError('Deployed baseline classifier checkpoint mismatch')
        deployed_pred=(vx@head['weight'].T+head['bias']).argmax(1)
    result=dict(name=args.name,**metadata,source_commit=source_commit,dataset=args.dataset,partition=args.partition,forget_target=protocol.get('target_class',0),
        num_classes=len(set(y)),method=args.method,seed=args.seed,neighbor_classes=neighbors,protocol_manifest_sha256=protocol.get('manifest_sha256'),
        before=accuracy(before,vy,neighbors),deployed_after=accuracy(deployed_pred,vy,neighbors),fixed_after=accuracy(fixed_pred,vy,neighbors),fresh_after=accuracy(fresh_pred,vy,neighbors),
        fresh_probe_converged=fresh['converged'],fresh_probe_selected_C=fresh['selected_C'],deployed_paired_delta=paired_delta(before,deployed_pred,vy),fresh_paired_delta=paired_delta(before,fresh_pred,vy),
        runtime_seconds=time.perf_counter()-started,scope='Primary classification evaluation. Deployed head may be optimized by classifier-based baselines; common fixed head and fresh head reported separately. Validation results are developmental, not a blind test or deletion proof.')
    np.savez_compressed(out/'predictions.npz',ids=split[args.partition],labels=vy,before=before,fixed=fixed_pred,fresh=fresh_pred,deployed=deployed_pred)
    if sha256_file(metadata['checkpoint'])!=metadata['checkpoint_sha256']:raise RuntimeError('Evaluated encoder checkpoint changed')
    write_json(out/'report.json',result);eid='benchmark-classification-'+args.name
    if eid not in completed_ids('RESULTS.csv'):
        append_result('RESULTS.csv',dict(experiment_id=eid,git_commit=source_commit,dataset=args.dataset,model='official-ijepa-vit-huge14',checkpoint_hash=metadata['checkpoint_sha256'],forget_target=protocol.get('target_class',0),seed=args.seed,method=args.method,
            forget_accuracy=result['deployed_after']['forget'],retain_accuracy=result['deployed_after']['retain'],neighbor_accuracy=result['deployed_after']['neighbor'],linear_recovery=result['fresh_after']['forget'],checkpoint_path=metadata['checkpoint'],runtime_seconds=result['runtime_seconds'],status='complete'))
    print(json.dumps({k:v for k,v in result.items() if k not in ('before','deployed_after','fixed_after','fresh_after')},indent=2))
    print(json.dumps({k:{m:result[k][m] for m in ('forget','retain','neighbor')} for k in ('before','deployed_after','fixed_after','fresh_after')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--dataset',required=True);p.add_argument('--checkpoint',default='original');p.add_argument('--deployed-head')
    p.add_argument('--method',default='original');p.add_argument('--seed',type=int,default=0);p.add_argument('--partition',choices=('validation','holdout'),default='validation');run(p.parse_args())
