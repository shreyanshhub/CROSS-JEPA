"""Direct optimization of context encoder, predictor AND target encoder."""
import argparse,os
variant=os.getenv("VARIANT","full")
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
from review.strict_load import load_system
from cpt_jepa.whole_jepa import frozen_reference,system_profiles,released_state,component_changes,COMPONENTS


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


def crossfit(values,nf):
    """Swap two disjoint folds. Every point contributes through the fit and the ranking."""
    assert nf%2==0 and (len(values)-nf)%2==0
    nf2=nf//2
    nr2=(len(values)-nf)//2
    # (fold, view, image, coordinate)
    x=torch.cat((values[:nf].reshape(2,nf2,*values.shape[1:]),
                 values[nf:].reshape(2,nr2,*values.shape[1:])),1).transpose(1,2).float()
    mean=x.mean(2,keepdim=True)
    std=x.std(2,unbiased=False,keepdim=True).clamp_min(.01)
    s=(x-mean)/std
    q=((x if variant=="same" else x.flip(0))-mean)/std
    a=torch.cat((s,q),2)
    u=F.normalize(a,dim=-1)
    sim=u@u.transpose(-1,-2)
    gram=(a@a.transpose(-1,-2))/a.size(-1)
    diag=gram.diagonal(dim1=-2,dim2=-1)
    raw=(diag.unsqueeze(-1)+diag.unsqueeze(-2)-2*gram).clamp_min(0)
    # Include a joint feature kernel and a radial kernel with no unit normalization.
    sim=torch.cat((sim,sim.mean(1,keepdim=True)),1)
    raw=torch.cat((raw,raw.mean(1,keepdim=True)),1)
    dist=(2-2*sim).clamp_min(0)
    radial=sum(torch.exp(-dist/h) for h in (.125,.5,2.))/3
    K=1+torch.stack([sim,radial,torch.exp(-.5*raw)])
    n=nf2+nr2
    y=K.new_ones(n);y[nf2:]=-1
    invweight=torch.where(y>0,2*nf2/n,2*nr2/n)
    ridge=K.new_tensor([.1,.03,.1])[:,None,None,None,None]
    if variant=="linear":K,ridge=K[:1],ridge[:1]
    alpha=torch.linalg.solve(K[...,:n,:n]+ridge*torch.diag(invweight),y[:,None])
    prediction=(K[...,n:,:n]@alpha).squeeze(-1)
    p=(prediction-prediction.mean(-1,keepdim=True))/prediction.std(-1,keepdim=True,unbiased=False).clamp_min(1e-5)
    difference=p[...,:nf2,None]-p[...,None,nf2:]
    ranking=(2*torch.sigmoid(2*difference).mean((-1,-2))-1).square()
    gap=(difference.mean((-1,-2))/2).square()
    # gap supplies gradients when pairwise order is nearly perfect.
    rho={"rho0":0.,"rho1":1.}.get(variant,.65)
    per_view=(rho*ranking+(1-rho)*gap).mean((0,1))
    if variant=="uniform":return (.45*per_view[:3].mean()+.35*per_view.mean())/.8
    return .45*per_view[:3].mean()+.35*per_view.mean()+.2*(per_view.softmax(0)*per_view).sum()

def score_v2(values,teacher,nf,w,b,exclude,labels,args):
    # A shared standardized geometry per representation. Do not let retained
    # examples move towards the forget set to make the attack fail.
    ref=teacher.transpose(0,1)
    center=ref.mean(1,keepdim=True)
    scale=ref.std(1,unbiased=False,keepdim=True).clamp_min(.02)
    z=(torch.cat([values[:nf],values[nf:].detach()]).transpose(0,1)-center)/scale
    n=z.size(1)
    gram=z@z.transpose(1,2)/z.size(-1)
    diag=gram.diagonal(dim1=-2,dim2=-1)
    d=(diag.unsqueeze(2)+diag.unsqueeze(1)-2*gram).clamp_min(0)
    # Include a joint kernel to capture cross-component correlations.
    k=.5*torch.exp(-.5*d)+.25*torch.exp(-2*d)+.25*gram
    k=torch.cat([k,torch.exp(-.5*d.mean(0,keepdim=True))])
    y=z.new_full((n,),-1.);y[:nf]=1.
    mass=torch.where(y>0,1./nf,1./(n-nf))
    # Difference of kernel means. Within-forget similarities penalize collapse.
    contrast=mass*y
    mmd=contrast@k@contrast
    # Leave-one-out ridge predictions via the diagonal of the inverse.
    # All images act as queries, without fitting one model per query.
    inv=torch.linalg.inv(k+1.+torch.diag(.2/(n*mass)))
    score=y-(inv@y)/inv.diagonal(dim1=-2,dim2=-1)
    risk=(score.square()*mass).sum(-1)/2
    def combine(t):
        return .5*t[:3].mean()+.5*t.mean()
    matching=combine(mmd)
    recover=combine(risk)
    logits=torch.einsum('nvd,vcd->nvc',values[:,:3],w)+b
    orig=torch.einsum('nvd,vcd->nvc',teacher[:,:3],w)+b
    keep=torch.ones(w.shape[1],device=w.device,dtype=torch.bool)
    keep[list(exclude)]=False
    # Stop suppressing the old class once it is below the strongest retained one.
    lf=logits[:nf]
    margin=F.softplus(lf[:,:,~keep].amax(-1)-lf[:,:,keep].amax(-1)+1.).mean()
    ce=F.cross_entropy(logits[nf:].flatten(0,1),labels.repeat_interleave(3))
    kl=teacher_kl(logits[nf:].flatten(0,1),orig.flatten(0,1))
    anchor=retention(values[nf:],teacher)
    rank=crossfit(values,nf)
    loss=args.rank_weight*rank+args.match*matching+args.recover*recover+args.margin*margin+args.retain_weight*anchor+args.retain_logit_weight*kl+args.ce*ce
    return loss,{k:float(v.detach()) for k,v in dict(rank=rank,mmd=matching,loo=recover,margin=margin,ce=ce,kl=kl,anchor=anchor).items()}


def _run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);receipt=out/('smoke.json' if args.smoke else 'report.json')
    if receipt.exists():print(receipt.read_text());return
    from review.reuse import reuse
    if reuse(args):return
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
    active={"context":["encoder"],"target":["target_encoder"],"predictor":["predictor"],"frozen":["encoder","predictor"]}.get(variant,COMPONENTS)
    for name in COMPONENTS:
        if name not in active:getattr(system,name).requires_grad_(False)
    parameters=[p for p in system.parameters() if p.requires_grad]
    for ab,k in dict(nommd="match",noloo="recover",nomargin="margin",noce="ce").items():
        if variant==ab:setattr(args,k,0.)
    optimizer=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=.001,foreach=False)
    source_heads=None
    if True:
        h=np.load(args.source_heads or Path('results/whole_classification')/(args.dataset+'-original')/'heads.npz')
        if h['checkpoint_sha256'].item()!=(metadata['checkpoint_sha256'] if args.source_heads else PRISTINE_HASH):raise RuntimeError('Whole-system source-head mismatch')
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
    from review.frozen_cache import Reference
    cache=Reference(args.seed==0 and (len(forget)==1 and (variant!='locked' or forget[0]==0)),args.microbatch,True)
    parent_args=args
    parent_name=args.name
    prefixes={int(k):v for k,v in json.loads(os.getenv("PREFIXES","{}")).items()}
    assert not prefixes or (getattr(args,'method',None)!='scrub' and all(0<t<args.steps for t in prefixes))
    for step in range(start,args.steps):
        optimizer.zero_grad()
        sf,sr=args.support_forget,args.support_retain;nf=sf+args.query_forget;nr=sr+args.query_retain
        f=balanced_forget_samples(perclass,forget,sf,args.query_forget,rng);r=rng.choice(ri,nr,replace=False);images=augmented_batch(raw,np.concatenate([f,r]),rng)
        seeds=rng.integers(100000,100000000,size=1);npred=int(rng.choice([1,2,4])) if args.target_blocks is None else args.target_blocks
        bank=BatchMaskBank(len(images),seeds,npred=npred);families=(0,)
        def reference_batch():
            teacher=[]
            with torch.no_grad():
                for offset in range(nf,len(images),args.microbatch):
                    with torch.autocast('cuda',dtype=torch.bfloat16):teacher.append(system_profiles(reference,images[offset:offset+args.microbatch],families,bank,offset).float())
            return torch.cat(teacher)
        teacher=cache.get(images[nf:],bank,nf,reference_batch)
        targets=torch.tensor([ds.targets[i] for i in r],device='cuda',dtype=torch.long)
        def objective(values):
            return score_v2(values,teacher,nf,*source_heads,exclude,targets,args)
        loss,parts=cached_profile_backward(lambda x,offset:system_profiles(system,x,families,bank,offset),images,objective,args.microbatch,
            context_factory=lambda:torch.autocast('cuda',dtype=torch.bfloat16),with_offsets=True)
        last_gradients={name:float(torch.stack([p.grad.detach().norm().square() for p in getattr(system,name).parameters() if p.grad is not None]).sum().sqrt()) for name in active}
        if any(value==0 or not np.isfinite(value) for value in last_gradients.values()):raise RuntimeError('A learned JEPA component received no finite unlearning gradient')
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step()
        record=dict(step=step+1,loss=float(loss),gradient_norm=float(norm),component_gradient_norms=last_gradients,episode_masks=bank.receipt(),**parts)
        with (out/'loss.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        if args.checkpoint_every>0 and (step+1)%args.checkpoint_every==0 and step+1<args.steps:
            temporary=training.with_suffix('.tmp');torch.save(dict(**released_state(system),optimizer=optimizer.state_dict(),step=step+1,elapsed=elapsed+time.perf_counter()-started,
                rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),config=vars(args)),temporary);temporary.replace(training)
        if step+1 in prefixes:
            def emit_prefix():
                import shutil
                name=prefixes[step+1]
                out=Path('review_run/models')/name
                out.mkdir(exist_ok=True,parents=True)
                receipt=out/'report.json'
                parent=Path('review_run/models')/parent_name
                for file in ('loss.jsonl','cmd.json'):shutil.copyfile(parent/file,out/file)
                args=argparse.Namespace(**vars(parent_args))
                args.steps=step+1
                args.name=name
                if hasattr(args,'output'):args.output=str(out)
                args.shared_trajectory=parent_name
                optimization_runtime=elapsed+time.perf_counter()-started
                weights=out/'whole-jepa.pth.tar';temporary=weights.with_suffix('.tmp')
                torch.save(dict(**released_state(system),release_schema='complete-jepa-v1',source_sha256=metadata["checkpoint_sha256"]),temporary);temporary.replace(weights)
                source_state=torch.load(metadata["checkpoint"],map_location='cpu',mmap=True,weights_only=False);changes=component_changes(system,source_state);del source_state
                if any(bool(v['changed_parameters'])!=(k in active) for k,v in changes.items()):raise RuntimeError('A released learned component is unchanged')
                if sha256_file(PRISTINE)!=PRISTINE_HASH:raise RuntimeError('Pristine source JEPA changed')
                report=dict(**vars(args),source_commit=source_commit,source_provenance=provenance,checkpoint=str(weights),checkpoint_sha256=sha256_file(weights),source_checkpoint_sha256=metadata["checkpoint_sha256"],
                    variant=variant,components=list(active),component_changes=changes,last_component_gradient_norms=last_gradients,optimizer='AdamW foreach=False; fp32 trainable weights and states',
                    reference='Frozen source triplet used only during training; bf16 linear/conv storage with fp32 normalization/positions matches bf16-autocast reference',
                    released_components='See component_changes for the edited weights; no original teacher/encoder in release',
                    source_classifier_access='Common pre-deletion classifiers, fitted only on source-probe data, available to all methods',
                    num_forget=len(fi),num_retain=len(ri),optimization_runtime_seconds=optimization_runtime,end_to_end_seconds=time.perf_counter()-started_all,
                    peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,scientific_scope=protocol.get('scientific_scope','Transfer concept erasure; no training-example deletion proof'),
                    status='complete_optimization_whole_system_accuracy_required',novelty='unverified')
                report['forget_classes']=list(forget);report['excluded_retain_classes']=list(exclude);report['stage_initialization']=metadata['checkpoint'];report['stage_initialization_sha256']=metadata['checkpoint_sha256'];report['reference_cache']=dict(hits=cache.hits,misses=cache.misses);write_json(receipt,report)
            emit_prefix()
    optimization_runtime=elapsed+time.perf_counter()-started
    weights=out/'whole-jepa.pth.tar';temporary=weights.with_suffix('.tmp')
    torch.save(dict(**released_state(system),release_schema='complete-jepa-v1',source_sha256=metadata["checkpoint_sha256"]),temporary);temporary.replace(weights)
    source_state=torch.load(metadata["checkpoint"],map_location='cpu',mmap=True,weights_only=False);changes=component_changes(system,source_state);del source_state
    if any(bool(v['changed_parameters'])!=(k in active) for k,v in changes.items()):raise RuntimeError('A released learned component is unchanged')
    if sha256_file(PRISTINE)!=PRISTINE_HASH:raise RuntimeError('Pristine source JEPA changed')
    report=dict(**vars(args),source_commit=source_commit,source_provenance=provenance,checkpoint=str(weights),checkpoint_sha256=sha256_file(weights),source_checkpoint_sha256=metadata["checkpoint_sha256"],
        variant=variant,components=list(active),component_changes=changes,last_component_gradient_norms=last_gradients,optimizer='AdamW foreach=False; fp32 trainable weights and states',
        reference='Frozen source triplet used only during training; bf16 linear/conv storage with fp32 normalization/positions matches bf16-autocast reference',
        released_components='See component_changes for the edited weights; no original teacher/encoder in release',
        source_classifier_access='Common pre-deletion classifiers, fitted only on source-probe data, available to all methods',
        num_forget=len(fi),num_retain=len(ri),optimization_runtime_seconds=optimization_runtime,end_to_end_seconds=time.perf_counter()-started_all,
        peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,scientific_scope=protocol.get('scientific_scope','Transfer concept erasure; no training-example deletion proof'),
        status='complete_optimization_whole_system_accuracy_required',novelty='unverified')
    report['forget_classes']=list(forget);report['excluded_retain_classes']=list(exclude);report['stage_initialization']=metadata['checkpoint'];report['stage_initialization_sha256']=metadata['checkpoint_sha256'];report['reference_cache']=dict(hits=cache.hits,misses=cache.misses);write_json(receipt,report)
    print(json.dumps(report,indent=2))


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'job.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX);_run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--forget-classes',required=True);p.add_argument('--exclude-classes',required=True);p.add_argument('--initial-checkpoint',default='original');p.add_argument('--name',required=True);p.add_argument('--dataset',default='cifar100');p.add_argument('--steps',type=int,default=100)
    p.add_argument('--lr',type=float,default=3e-5);p.add_argument('--retain-weight',type=float,default=10.);p.add_argument('--retain-logit-weight',type=float,default=0.)
    p.add_argument('--support-forget',type=int,default=16);p.add_argument('--support-retain',type=int,default=128);p.add_argument('--query-forget',type=int,default=16);p.add_argument('--query-retain',type=int,default=32)
    p.add_argument('--microbatch',type=int,default=4);p.add_argument('--checkpoint-every',type=int,default=100);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--target-blocks',type=int,choices=(1,2,4))
    p.add_argument('--rank-weight',type=float,default=1.);p.add_argument('--source-heads');p.add_argument('--match',type=float,default=1.);p.add_argument('--recover',type=float,default=.5)
    p.add_argument('--margin',type=float,default=.04);p.add_argument('--ce',type=float,default=.06)
    p.add_argument('--hard-attacks',action='store_true');p.add_argument('--wide-attacks',action='store_true');p.add_argument('--resume-from');p.add_argument('--smoke',action='store_true');run(p.parse_args())
