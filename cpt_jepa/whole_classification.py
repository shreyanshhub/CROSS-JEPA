"""Before/after deployed and fresh FA–RA for every complete-JEPA component."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .benchmark_runtime import load_benchmark,clean_batch
from .classification_audit import accuracy,paired_delta
from .decouple_study import write_json
from .foundation_profiles import MaskBank
from .foundation_runtime import PRISTINE_HASH
from .state import append_result,completed_ids
from .research_provenance import snapshot
from .probe_runtime import fitted_readouts
from .upstream import git_commit,sha256_file
from .whole_jepa import load_system,system_profiles,prepare_inference_storage

BRANCHES=('context','target','predictor')


def legacy_context(dataset,part,ids):
    """Reuse completed original-context work; the other branches are still new."""
    folder=Path('results/benchmark_classification')/(dataset+'-original')/('cache-'+part)
    if dataset=='cifar100':folder=Path('results/foundation_audit/original')/('cache-'+part)
    if not folder.exists():return None
    values=[];ordered=[]
    for path in sorted(folder.glob('*.npz')):
        z=np.load(path)
        if z['checkpoint_sha256'].item()!=PRISTINE_HASH:raise RuntimeError('Reused context cache source mismatch')
        values.append(z['features'] if 'features' in z else z['profiles'][:,0]);ordered.extend(z['ids'].tolist())
    if ordered!=ids:raise RuntimeError('Reused context cache sample mismatch')
    return np.concatenate(values)


@torch.no_grad()
def embeddings(system,ds,ids,out,digest,bank,context=None,batch_size=16):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);arrays=[]
    geometry=hashlib.sha256(str((bank.receipt(),(0,1),repr(ds.transform),getattr(ds,'classes',None))).encode()).hexdigest()
    for offset in range(0,len(ids),batch_size):
        selected=ids[offset:offset+batch_size];path=out/f'{offset:06d}.npz'
        if path.exists():
            z=np.load(path)
            if z['checkpoint_sha256'].item()!=digest or z['ids'].tolist()!=selected or z['geometry'].item()!=geometry:raise RuntimeError('Complete-system feature cache mismatch')
            arrays.append(z['features']);continue
        images=clean_batch(ds,selected);existing=None if context is None else torch.tensor(context[offset:offset+len(selected)],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):x=system_profiles(system,images,(0,1),bank,depths=False,context_embedding=existing).float().cpu().numpy()
        if not np.isfinite(x).all():raise RuntimeError('Nonfinite complete-system readout')
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as stream:np.savez_compressed(stream,features=x,ids=selected,checkpoint_sha256=digest,geometry=geometry)
        temporary.replace(path);arrays.append(x)
        if offset%1024==0:print(f'whole-system readouts {offset+len(selected)}/{len(ids)}',flush=True)
    return np.concatenate(arrays)


def _run(args):
    out=Path('results/whole_classification')/args.name
    if (out/'report.json').exists():print((out/'report.json').read_text());return
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8);torch.manual_seed(0);started=time.perf_counter();source_commit=git_commit()
    provenance=snapshot(out,args.dataset)
    ds,raw,protocol=load_benchmark(args.dataset);del raw;split=protocol['splits'];system,metadata=load_system(args.checkpoint)
    for p in system.parameters():p.requires_grad=False
    inference_storage=prepare_inference_storage(system)
    bank=MaskBank(families=(0,1));probe_cache=out/'cache-probe'
    if args.partition=='holdout':
        previous=Path('results/whole_classification')/args.name.removesuffix('-holdout')
        if (previous/'report.json').exists():
            z=json.loads((previous/'report.json').read_text())
            if z['checkpoint_sha256']!=metadata['checkpoint_sha256']:raise RuntimeError('Holdout source checkpoint changed')
            probe_cache=previous/'cache-probe'
    source=args.checkpoint=='original'
    tx=embeddings(system,ds,split['probe'],probe_cache,metadata['checkpoint_sha256'],bank,legacy_context(args.dataset,'probe',split['probe']) if source else None)
    vx=embeddings(system,ds,split[args.partition],out/('cache-'+args.partition),metadata['checkpoint_sha256'],bank,
        legacy_context(args.dataset,args.partition,split[args.partition]) if source and args.partition=='validation' else None)
    del system;torch.cuda.empty_cache()
    y=np.array(ds.targets)[split['probe']];vy=np.array(ds.targets)[split[args.partition]];neighbors=protocol['neighbor_classes']
    if not neighbors:
        if not source or args.partition!='validation':raise RuntimeError('Freeze source neighbors before edited or holdout evaluation')
        means=np.stack([tx[y==i,0].mean(0) for i in sorted(set(y))]);means/=np.linalg.norm(means,axis=1,keepdims=True).clip(1e-12)
        neighbors=[int(i) for i in np.argsort(-(means@means[0])) if i!=0][:4];protocol['neighbor_classes']=neighbors
        protocol['neighbor_selection']='Four original context-encoder probe centroid neighbors, frozen before unlearning'
        write_json(Path('results/benchmark_protocol')/args.dataset/'protocol.json',protocol)
    source_dir=Path('results/whole_classification')/(args.dataset+'-original')
    source_head=None if source else np.load(source_dir/'heads.npz')
    if source_head is not None and source_head['checkpoint_sha256'].item()!=PRISTINE_HASH:raise RuntimeError('Pre-deletion whole-system heads mismatch')
    deployed=None;path=Path(metadata['checkpoint']).parent/'deployed_heads.npz'
    if not source and path.exists():
        deployed=np.load(path)
        if deployed['checkpoint_sha256'].item()!=metadata['checkpoint_sha256']:raise RuntimeError('Deployed whole-system classifier mismatch')
    source_predictions=None
    if not source:
        before_dir=source_dir if args.partition=='validation' else source_dir.with_name(source_dir.name+'-holdout')
        source_predictions=np.load(before_dir/'predictions.npz')
        if source_predictions['ids'].tolist()!=split[args.partition]:raise RuntimeError('Whole-system before/after image mismatch')
    predictions=dict(ids=split[args.partition],labels=vy);rows={};weights=[];biases=[]
    probe_location=out if args.partition=='validation' else previous
    fitted,probe_execution=fitted_readouts(tx,y,vx,split['probe'],metadata['checkpoint_sha256'],probe_location/'fitted-probes-v1')
    for i,branch in enumerate(BRANCHES):
        result=fitted[i];w,b,fresh=result['weight'],result['bias'],result['fresh'];weights.append(w);biases.append(b)
        before=fresh if source else source_predictions[branch+'_fresh']
        sw,sb=(w,b) if source else (source_head['weight'][i],source_head['bias'][i])
        fixed=(vx[:,i]@sw.T+sb).argmax(1)
        dep=fixed if deployed is None else (vx[:,i]@deployed['weight'][i].T+deployed['bias'][i]).argmax(1)
        rows[branch]=dict(before=accuracy(before,vy,neighbors),deployed_after=accuracy(dep,vy,neighbors),fixed_after=accuracy(fixed,vy,neighbors),fresh_after=accuracy(fresh,vy,neighbors),
            deployed_paired_delta=paired_delta(before,dep,vy),fresh_paired_delta=paired_delta(before,fresh,vy),fresh_probe_converged=result['converged'],selected_C=result['selected_C'])
        predictions[branch+'_fresh']=fresh;predictions[branch+'_fixed']=fixed;predictions[branch+'_deployed']=dep;predictions[branch+'_before']=before
    np.savez_compressed(out/'heads.npz',weight=np.stack(weights),bias=np.stack(biases),checkpoint_sha256=metadata['checkpoint_sha256'])
    np.savez_compressed(out/'predictions.npz',**predictions)
    report=dict(name=args.name,**metadata,source_commit=source_commit,source_provenance=provenance,dataset=args.dataset,method=args.method,seed=args.seed,partition=args.partition,
        target_class=protocol.get('target_class',0),num_classes=len(set(y)),mask_families=[0,1],readouts=rows,
        maximum_deployed_FA=max(r['deployed_after']['forget'] for r in rows.values()),maximum_fresh_FA=max(r['fresh_after']['forget'] for r in rows.values()),
        maximum_original_FA=max(r['before']['forget'] for r in rows.values()),
        worst_deployed_RA_change=min(r['deployed_after']['retain']-r['before']['retain'] for r in rows.values()),
        worst_fresh_RA_change=min(r['fresh_after']['retain']-r['before']['retain'] for r in rows.values()),
        runtime_seconds=time.perf_counter()-started,probe_execution=probe_execution,inference_storage=inference_storage,scope='All three edited JEPA components. Separate readouts prevent an unchanged target encoder being hidden by averaging. Primary fixed mask protocol; unseen-mask and joint nonlinear recovery remain additional audits.')
    if sha256_file(metadata['checkpoint'])!=metadata['checkpoint_sha256']:raise RuntimeError('Complete JEPA changed during evaluation')
    write_json(out/'report.json',report);eid='whole-classification-'+args.name
    if eid not in completed_ids('RESULTS.csv'):
        append_result('RESULTS.csv',dict(experiment_id=eid,git_commit=source_commit,dataset=args.dataset,model='complete-official-ijepa-vit-huge14',checkpoint_hash=metadata['checkpoint_sha256'],forget_target=protocol.get('target_class',0),seed=args.seed,method=args.method,
            forget_accuracy=report['maximum_deployed_FA'],retain_accuracy=rows['context']['deployed_after']['retain'],linear_recovery=report['maximum_fresh_FA'],checkpoint_path=metadata['checkpoint'],runtime_seconds=report['runtime_seconds'],status='complete'))
    print(json.dumps({branch:{key:{m:r[key][m] for m in ('forget','retain','neighbor')} for key in ('before','deployed_after','fresh_after')} for branch,r in rows.items()},indent=2))


def run(args):
    import fcntl
    out=Path('results/whole_classification')/args.name;out.mkdir(parents=True,exist_ok=True)
    with (out/'job.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX);_run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--dataset',required=True);p.add_argument('--checkpoint',default='original')
    p.add_argument('--method',default='original');p.add_argument('--seed',type=int,default=0);p.add_argument('--partition',choices=('validation','holdout'),default='validation');run(p.parse_args())
