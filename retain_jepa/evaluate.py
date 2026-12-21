"""Evaluate random-initialized retain-only JEPA without changing main results."""
import argparse
import fcntl
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from .common import benchmark,erb,random_system,sha256,write_json

BRANCHES=('context','target','predictor')


def summarize(readouts):
    summary={}
    for mode in ('retain_head','fresh_after'):
        summary[mode]={key:statistics.mean(row[mode][key] for row in readouts.values())
                       for key in ('forget','retain','ERB')}
    return summary


def run(args):
    from cpt_jepa.classification_audit import accuracy
    from cpt_jepa.foundation_profiles import MaskBank
    from cpt_jepa.probe_runtime import fitted_readouts
    from cpt_jepa.whole_classification import embeddings
    from cpt_jepa.whole_jepa import prepare_inference_storage
    root=Path(args.output);out=root/args.partition;out.mkdir(parents=True,exist_ok=True)
    with (out/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (out/'report.json').exists():return
        started=time.perf_counter();torch.set_num_threads(8);torch.manual_seed(0)
        report=json.loads((root/'training-report.json').read_text());checkpoint=root/'whole-jepa.pth.tar'
        if report['steps']!=1000 or report['pretrained_weights_used'] or report['forget_training_images']:
            raise RuntimeError('Reference training scope mismatch')
        digest=sha256(checkpoint)
        if digest!=report['checkpoint_sha256']:raise RuntimeError('Reference checkpoint changed')
        ds,protocol=benchmark(args.base_root,args.dataset);split=protocol['splits']
        system=random_system(args.seed)
        state=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
        if state['source_checkpoint'] is not None or state['initialization_seed']!=args.seed:
            raise RuntimeError('Expected a randomly initialized retain-only reference')
        for name in ('encoder','predictor','target_encoder'):getattr(system,name).load_state_dict(state[name],strict=True)
        del state;system.eval()
        for p in system.parameters():p.requires_grad=False
        storage=prepare_inference_storage(system);bank=MaskBank(families=(0,1))
        tx=embeddings(system,ds,split['probe'],root/'cache-probe',digest,bank)
        vx=embeddings(system,ds,split[args.partition],root/('cache-'+args.partition),digest,bank)
        del system;torch.cuda.empty_cache()
        y=np.asarray(ds.targets)[split['probe']];vy=np.asarray(ds.targets)[split[args.partition]]
        fresh,execution=fitted_readouts(tx,y,vx,split['probe'],digest,root/'fresh-probes')
        retained=y!=0;retain_probe_ids=np.asarray(split['probe'])[retained].tolist()
        deployed,retain_execution=fitted_readouts(tx[retained],y[retained],vx,retain_probe_ids,digest,root/'retain-probes')
        rows={};predictions=dict(ids=split[args.partition],labels=vy)
        for branch,f,r in zip(BRANCHES,fresh,deployed):
            rows[branch]={}
            for mode,result in [('retain_head',r),('fresh_after',f)]:
                value=accuracy(result['fresh'],vy,protocol['neighbor_classes']);value['ERB']=erb(value['forget'],value['retain'])
                rows[branch][mode]=value
                rows[branch][mode+'_fit']=dict(selected_C=result['selected_C'],converged=result['converged'])
                predictions[branch+'_'+mode]=result['fresh']
        np.savez_compressed(out/'predictions.npz',**predictions)
        if sha256(checkpoint)!=digest:raise RuntimeError('Reference checkpoint changed during evaluation')
        write_json(out/'report.json',dict(dataset=args.dataset,seed=args.seed,partition=args.partition,updates=1000,
            method='Retain-only JEPA from scratch (1000 updates)',checkpoint_sha256=digest,
            readouts=rows,average=summarize(rows),runtime_seconds=time.perf_counter()-started,
            probe_execution=execution,retain_probe_execution=retain_execution,inference_storage=storage,
            interpretation='The retain-only task head has no forgotten-class output, so its FA=0 is structural. Fresh all-class probe accuracy measures recoverable information and is the comparable recovery endpoint.',
            scope='Benchmark-level budgeted native JEPA training from random weights; not a converged or exact pretraining-deletion oracle. Probe models select C only within the probe partition; validation and holdout are evaluation only.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-root',default='/workspace');p.add_argument('--dataset',required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--partition',choices=['validation','holdout'],required=True);p.add_argument('--output',required=True)
    run(p.parse_args())
