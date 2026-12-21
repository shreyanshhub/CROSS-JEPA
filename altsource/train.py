"""Direct optimization of context encoder, predictor AND target encoder."""
import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cpt_jepa.benchmark_runtime import load_benchmark,augmented_batch
from cpt_jepa.decouple_study import write_json
from cpt_jepa.foundation_profiles import BatchMaskBank
from cpt_jepa.foundation_runtime import PRISTINE,PRISTINE_HASH
from cpt_jepa.gradient_cache import cached_profile_backward
from cpt_jepa.mask_revoke import retention
from cpt_jepa.recovery_game import recovery_risk
from cpt_jepa.research_baselines import teacher_kl
from cpt_jepa.research_provenance import snapshot
from cpt_jepa.state import append_result,completed_ids
from cpt_jepa.upstream import git_commit,sha256_file
from cpt_jepa.whole_jepa import load_system,frozen_reference,system_profiles,released_state,component_changes,COMPONENTS


def balanced_forget_samples(perclass,classes,support_count,query_count,rng):
    if min(support_count,query_count)<len(classes):raise ValueError('Each forgotten class needs both support and query examples')
    support=[];query=[]
    for i,c in enumerate(classes):
        ns=support_count//len(classes)+(i<support_count%len(classes))
        nq=query_count//len(classes)+(i<query_count%len(classes))
        selected=rng.choice(perclass[c],ns+nq,replace=False)
        support.extend(selected[:ns]);query.extend(selected[ns:])
    rng.shuffle(support);rng.shuffle(query)
    return np.asarray(support+query,dtype=np.int64)


def _run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);receipt=out/('smoke.json' if args.smoke else 'report.json')
    if receipt.exists():print(receipt.read_text());return
    torch.set_num_threads(8);torch.manual_seed(args.seed);rng=np.random.default_rng(105+args.seed);started_all=time.perf_counter();source_commit=git_commit()
    provenance=snapshot(out,args.dataset)
    ds,raw,protocol=load_benchmark(args.dataset)
    if args.dataset=='cifar100':
        excluded=set(protocol['splits']['probe']+protocol['splits']['validation']+protocol['splits']['anchors']);ids=[i for i in range(len(ds)) if i not in excluded]
    else:ids=protocol['splits']['calibration']
    forget=tuple(int(v) for v in args.forget_classes.split(','));exclude=tuple(int(v) for v in args.exclude_classes.split(','));assert set(forget)<=set(exclude) and len(set(exclude))==len(exclude)
    perclass={c:np.array([i for i in ids if ds.targets[i]==c]) for c in forget};fi=np.concatenate(list(perclass.values()));ri=np.array([i for i in ids if ds.targets[i] not in exclude])
    if len(fi)<args.support_forget+args.query_forget or len(ri)<args.support_retain+args.query_retain:raise ValueError('Insufficient disjoint whole-JEPA calibration')
    system,metadata=load_system(args.initial_checkpoint);reference=frozen_reference(system)
    # Every learned component is optimized directly. Target encoder updates are
    # gradients during unlearning, not a nearly-unchanged pretraining EMA copy.
    parameters=[p for p in system.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=.001,foreach=False)
    source_heads=None
    if args.retain_logit_weight:
        h=np.load(args.source_heads)
        if h['checkpoint_sha256'].item()!=metadata['checkpoint_sha256']:raise RuntimeError('Alternative source-head mismatch')
        source_heads=(torch.tensor(h['weight'],device='cuda',dtype=torch.float32),torch.tensor(h['bias'],device='cuda',dtype=torch.float32))
    training=out/'training-resume.pth.tar';start=0;elapsed=0.;resume=training if training.exists() else (Path(args.resume_from) if args.resume_from else None)
    if resume:
        saved=torch.load(resume,map_location='cpu',mmap=True,weights_only=False)
        if saved['config']!=vars(args):raise RuntimeError('Whole-system resume configuration mismatch')
        for name in COMPONENTS:getattr(system,name).load_state_dict(saved[name],strict=True)
        optimizer.load_state_dict(saved['optimizer']);start=saved['step'];elapsed=saved['elapsed'];rng.bit_generator.state=saved['rng']
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
        for group in optimizer.param_groups:group['lr']=args.lr
        del saved
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats();last_gradients={}
    for step in range(start,args.steps):
        optimizer.zero_grad()
        sf,sr=args.support_forget,args.support_retain;nf=sf+args.query_forget;nr=sr+args.query_retain
        f=balanced_forget_samples(perclass,forget,sf,args.query_forget,rng);r=rng.choice(ri,nr,replace=False);images=augmented_batch(raw,np.concatenate([f,r]),rng)
        seeds=rng.integers(100000,100000000,size=2);npred=int(rng.choice([1,2,4])) if args.target_blocks is None else args.target_blocks
        bank=BatchMaskBank(len(images),seeds,npred=npred);families=(0,1)
        teacher=[]
        with torch.no_grad():
            for offset in range(nf,len(images),args.microbatch):
                with torch.autocast('cuda',dtype=torch.bfloat16):teacher.append(system_profiles(reference,images[offset:offset+args.microbatch],families,bank,offset).float())
        teacher=torch.cat(teacher);labels=torch.cat([torch.ones(sf,1,device='cuda'),-torch.ones(sr,1,device='cuda')])
        def objective(values):
            support=torch.cat([values[:sf],values[nf:nf+sr]]);query=torch.cat([values[sf:nf],values[nf+sr:]])
            risk=recovery_risk(support,labels,query,True,True,args.hard_attacks,args.wide_attacks,
                single_views=range(values.shape[1]),num_positive_query=args.query_forget)
            retain=retention(values[nf:],teacher);logit=retain.new_zeros(())
            if source_heads:
                w,b=source_heads
                logit=torch.stack([teacher_kl(F.linear(values[nf:,i],w[i],b[i]),F.linear(teacher[:,i],w[i],b[i])) for i in range(3)]).mean()
            loss=risk+args.retain_weight*retain+args.retain_logit_weight*logit
            return loss,dict(recovery_risk=float(risk.detach()),retain_loss=float(retain.detach()),retain_logit_loss=float(logit.detach()))
        loss,parts=cached_profile_backward(lambda x,offset:system_profiles(system,x,families,bank,offset),images,objective,args.microbatch,
            context_factory=lambda:torch.autocast('cuda',dtype=torch.bfloat16),with_offsets=True)
        last_gradients={name:float(torch.stack([p.grad.detach().norm().square() for p in getattr(system,name).parameters() if p.grad is not None]).sum().sqrt()) for name in COMPONENTS}
        if any(value==0 or not np.isfinite(value) for value in last_gradients.values()):raise RuntimeError('A learned JEPA component received no finite unlearning gradient')
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step()
        record=dict(step=step+1,loss=float(loss),gradient_norm=float(norm),component_gradient_norms=last_gradients,episode_masks=bank.receipt(),**parts)
        with (out/'loss.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        if (step+1)%args.checkpoint_every==0 or step+1==args.steps:
            temporary=training.with_suffix('.tmp');torch.save(dict(**released_state(system),optimizer=optimizer.state_dict(),step=step+1,elapsed=elapsed+time.perf_counter()-started,
                rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),config=vars(args)),temporary);temporary.replace(training)
    optimization_runtime=elapsed+time.perf_counter()-started
    weights=out/'whole-jepa.pth.tar';temporary=weights.with_suffix('.tmp')
    torch.save(dict(**released_state(system),release_schema='complete-jepa-v1',source_sha256=metadata['checkpoint_sha256']),temporary);temporary.replace(weights)
    source_state=torch.load(args.initial_checkpoint,map_location='cpu',mmap=True,weights_only=False);changes=component_changes(system,source_state);del source_state
    if any(v['changed_parameters']==0 for v in changes.values()):raise RuntimeError('A released learned component is unchanged')
    if sha256_file(args.initial_checkpoint)!=metadata['checkpoint_sha256']:raise RuntimeError('Alternative source JEPA changed')
    report=dict(**vars(args),source_commit=source_commit,source_provenance=provenance,checkpoint=str(weights),checkpoint_sha256=sha256_file(weights),source_checkpoint_sha256=metadata['checkpoint_sha256'],
        components=list(COMPONENTS),component_changes=changes,last_component_gradient_norms=last_gradients,optimizer='AdamW foreach=False; fp32 trainable weights and states',
        reference='Frozen source triplet used only during training; bf16 linear/conv storage with fp32 normalization/positions matches bf16-autocast reference',
        released_components='Edited context encoder, edited latent predictor, independently edited target encoder; no original teacher/encoder in release',
        source_classifier_access='Common pre-deletion classifiers, fitted only on source-probe data, available to all methods',
        num_forget=len(fi),num_retain=len(ri),optimization_runtime_seconds=optimization_runtime,end_to_end_seconds=time.perf_counter()-started_all,
        peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,scientific_scope=protocol.get('scientific_scope','Transfer concept erasure; no training-example deletion proof'),
        status='complete_optimization_whole_system_accuracy_required',novelty='unverified')
    report['forget_classes']=list(forget);report['excluded_retain_classes']=list(exclude);report['stage_initialization']=metadata['checkpoint'];report['stage_initialization_sha256']=metadata['checkpoint_sha256'];write_json(receipt,report)
    print(json.dumps(report,indent=2))


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'job.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX);_run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-heads',required=True);p.add_argument('--output',required=True);p.add_argument('--forget-classes',required=True);p.add_argument('--exclude-classes',required=True);p.add_argument('--initial-checkpoint',default='original');p.add_argument('--name',required=True);p.add_argument('--dataset',default='cifar100');p.add_argument('--steps',type=int,default=100)
    p.add_argument('--lr',type=float,default=3e-5);p.add_argument('--retain-weight',type=float,default=10.);p.add_argument('--retain-logit-weight',type=float,default=0.)
    p.add_argument('--support-forget',type=int,default=16);p.add_argument('--support-retain',type=int,default=128);p.add_argument('--query-forget',type=int,default=16);p.add_argument('--query-retain',type=int,default=32)
    p.add_argument('--microbatch',type=int,default=4);p.add_argument('--checkpoint-every',type=int,default=100);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--target-blocks',type=int,choices=(1,2,4))
    p.add_argument('--hard-attacks',action='store_true');p.add_argument('--wide-attacks',action='store_true');p.add_argument('--resume-from');p.add_argument('--smoke',action='store_true');run(p.parse_args())
