"""Seven published objectives ported to every native JEPA learned component."""
import argparse,os
FCLASS=int(os.getenv("REQUEST_CLASS","0"))
import copy
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.datasets.folder import default_loader

from cpt_jepa.benchmark_runtime import load_benchmark,augmented_batch
from cpt_jepa.decouple_study import write_json
from cpt_jepa.foundation_baselines import combined_objective,METHODS,UPSTREAM
from cpt_jepa.foundation_profiles import MaskBank,BatchMaskBank
from cpt_jepa.foundation_runtime import PRISTINE,PRISTINE_HASH
from cpt_jepa.gradient_cache import cached_profile_backward
from cpt_jepa.scar_baseline import shrunk_correlation,mahalanobis
from cpt_jepa.research_provenance import snapshot
from cpt_jepa.state import append_result,completed_ids
from cpt_jepa.upstream import IJepaAdapter,git_commit,sha256_file,_strip_distributed_prefix
from cpt_jepa.whole_classification import embeddings
from review.strict_load import load_system
from cpt_jepa.whole_jepa import WholeJEPA,frozen_reference,system_profiles,released_state,component_changes,COMPONENTS


class SystemHeads(nn.Module):
    def __init__(self,weight,bias):
        super().__init__();self.weight=nn.Parameter(torch.as_tensor(weight,dtype=torch.float32));self.bias=nn.Parameter(torch.as_tensor(bias,dtype=torch.float32))

    def forward(self,x):return torch.einsum('bcd,ckd->bck',x,self.weight)+self.bias[None]


def named_parameters(system,heads):
    result={'system.'+k:p for k,p in system.named_parameters() if p.requires_grad}
    result.update({'heads.'+k:p for k,p in heads.named_parameters()});return result


def saliency(system,heads,ds,forget,out,microbatch):
    path=out/'saliency.pth.tar';named=named_parameters(system,heads)
    if path.exists():return torch.load(path,map_location='cuda',weights_only=False)['mask']
    bank=MaskBank(families=(0,1));system.zero_grad();heads.zero_grad()
    for offset in range(0,len(forget),microbatch):
        ids=forget[offset:offset+microbatch];images=torch.stack([ds[int(i)][0] for i in ids]).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):values=system_profiles(system,images,(0,1),bank,depths=False)
        logits=heads(values.float());labels=torch.full((len(ids),),FCLASS,device='cuda',dtype=torch.long)
        loss=-torch.stack([F.cross_entropy(logits[:,i],labels) for i in range(3)]).mean();loss.backward()
    if any(p.grad is None for p in named.values()):raise RuntimeError('SalUn saliency did not reach every trainable component')
    flat=np.concatenate([p.grad.detach().abs().cpu().numpy().ravel() for p in named.values()]);keep=len(flat)//2;index=len(flat)-keep
    flat.partition(index);threshold=float(flat[index]);del flat
    ties=keep-sum(int((p.grad.abs()>threshold).sum()) for p in named.values());mask={}
    for name,p in named.items():
        values=p.grad.abs();selected=values>threshold
        if ties:
            indices=(values.flatten()==threshold).nonzero().flatten();n=min(ties,len(indices));selected.flatten()[indices[:n]]=True;ties-=n
        mask[name]=selected
    if ties:raise RuntimeError('Whole-system SalUn top-half mask count mismatch')
    torch.save(dict(mask={k:v.cpu() for k,v in mask.items()},selected_count=keep,threshold=threshold,source_sha256=PRISTINE_HASH),path)
    system.zero_grad();heads.zero_grad();return mask


def scar_statistics(reference,ds,ids,dataset):
    out=Path('review_run/scar')/dataset;out.mkdir(parents=True,exist_ok=True);path=Path('/base/artifacts/whole_source')/dataset/'scar-statistics.pth.tar' if FCLASS==0 else out/f'scar-{FCLASS}.pth.tar'
    with (out/'statistics.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
            if saved['source_sha256']!=PRISTINE_HASH or saved['ids']!=ids:raise RuntimeError('Whole-system SCAR statistics mismatch')
            return saved
        source=Path('/base/artifacts/whole_source')/dataset
        if FCLASS and (source/'scar-statistics.pth.tar').exists() and (source/'cache-calibration').is_dir():
            from review.scar_reuse import derive
            return derive(source,ids,np.asarray(ds.targets)[ids],FCLASS)
        bank=MaskBank(families=(0,1));x=embeddings(reference,ds,ids,out/'cache-calibration',PRISTINE_HASH,bank);y=np.array(ds.targets)[ids]
        means=[];precisions=[];assignments=[]
        for branch in range(3):
            bm=[];bp=[]
            for label in sorted(set(y)-{FCLASS}):
                group=torch.tensor(x[y==label,branch],device='cuda');bm.append(group.mean(0).cpu())
                bp.append(torch.linalg.pinv(shrunk_correlation(torch.cov(group.T)),hermitian=True).cpu())
            bm=torch.stack(bm);bp=torch.stack(bp);fv=torch.tensor(x[y==FCLASS,branch],device='cuda');parts=[]
            # Precision matrices stay on CPU except small chunks; SUN397 has
            # nearly eight GB across three branches at this feature dimension.
            for start in range(0,len(bm),8):parts.append(mahalanobis(fv,bm[start:start+8].cuda(),bp[start:start+8].cuda()).cpu())
            means.append(bm);precisions.append(bp);assignments.append(torch.cat(parts,dim=1).argmin(1))
        saved=dict(means=torch.stack(means),precision=torch.stack(precisions),assignments=torch.stack(assignments),forget_ids=np.array(ids)[y==FCLASS].tolist(),ids=ids,source_sha256=PRISTINE_HASH)
        torch.save(saved,path);return saved


def _run(args):
    if args.method=='bad_teacher':
        args.microbatch=min(args.microbatch,3)
        print('Bad Teacher microbatch',args.microbatch,flush=True)
    out=Path('review_run/models')/args.name;receipt=out/('smoke.json' if args.smoke else 'report.json')
    if receipt.exists():print(receipt.read_text());return
    from review.reuse import reuse
    if reuse(args):return
    torch.set_num_threads(8);torch.manual_seed(args.seed);rng=np.random.default_rng(61+args.seed);started_all=time.perf_counter();source_commit=git_commit()
    provenance=snapshot(out,args.dataset)
    ds,raw,protocol=load_benchmark(args.dataset);system,metadata=load_system();reference=frozen_reference(system)
    source=np.load(Path('review_run/source')/args.dataset/'heads.npz')
    if source['checkpoint_sha256'].item()!=PRISTINE_HASH:raise RuntimeError('Whole baseline source-head mismatch')
    heads=SystemHeads(source['weight'],source['bias']).cuda();teacher_heads=copy.deepcopy(heads).eval()
    for p in teacher_heads.parameters():p.requires_grad=False
    if args.dataset=='cifar100':
        s=protocol['splits'];excluded=set(s['probe']+s['validation']+s['anchors']);eligible=[i for i in range(len(ds)) if i not in excluded]
    else:eligible=protocol['splits']['calibration']
    fi=np.array([i for i in eligible if ds.targets[i]==FCLASS]);ri=np.array([i for i in eligible if ds.targets[i]!=FCLASS]);named=named_parameters(system,heads);parameters=list(named.values())
    if args.method=="sure":
        domain=np.random.default_rng(829).permutation(eligible)[:len(eligible)//5]
        fi=np.setdiff1d(fi,domain);ri=np.setdiff1d(ri,domain)
        heads.domain=nn.ModuleList([nn.Sequential(nn.Linear(1280,256),nn.ReLU(),nn.Linear(256,1)) for _ in range(3)]).cuda()
        parameters+=list(heads.domain.parameters())
    mask=restore=None;random_labels=None;bad_reference=bad_heads=None;stats=None;ood=None
    if args.method=='salun':
        mask=saliency(system,heads,ds,fi,out,2);random_labels=rng.integers(0,source['bias'].shape[1]-1,size=len(ds));random_labels+=random_labels>=FCLASS
        pristine=torch.load(PRISTINE,map_location='cpu',weights_only=False,mmap=True);restore={}
        for name in COMPONENTS:
            restore.update({'system.'+name+'.'+k:v for k,v in _strip_distributed_prefix(pristine[name]).items()})
        restore.update({'heads.'+k:v.detach().cpu().clone() for k,v in heads.named_parameters()})
    if args.method=='bad_teacher':
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(1729).get_state());e,p=IJepaAdapter().build('vit_huge',224,14,12,384)
            random_system=WholeJEPA(e,p,copy.deepcopy(e)).cuda().eval()
        bad_reference=frozen_reference(random_system);del random_system
        bad_heads=SystemHeads(torch.randn_like(heads.weight)*.01,torch.zeros_like(heads.bias)).cuda()
        for p in bad_heads.parameters():p.requires_grad=False
    if args.method=='scar':
        stats=scar_statistics(reference,ds,eligible,args.dataset);fi=np.array(stats['forget_ids'])
        external=json.loads(Path('/base/artifacts/data/external-splits-v1.json').read_text());ood=[r for r in external['images'] if r['dataset']=='imagenet-r' and r['role']=='unlearning_calibration'];ood_root=Path('/ood')
    if args.optimizer=='sgd':optimizer=torch.optim.SGD(parameters,lr=args.lr,momentum=.9,weight_decay=args.weight_decay,foreach=False)
    elif args.optimizer=='adam':optimizer=torch.optim.Adam(parameters,lr=args.lr,weight_decay=args.weight_decay,foreach=False)
    else:optimizer=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=args.weight_decay,foreach=False)
    training=out/'training-resume.pth.tar';resume=training if training.exists() else (Path(args.resume_from) if args.resume_from else None);start=0;elapsed=0.
    if resume:
        z=torch.load(resume,map_location='cpu',mmap=True,weights_only=False)
        if any(z['config'][k]!=getattr(args,k) for k in ('method','dataset','optimizer')):raise RuntimeError('Whole baseline resume mismatch')
        if args.method=='scrub' and z['config']['steps']!=args.steps:raise RuntimeError('SCRUB must start fresh when changing its max/min schedule horizon')
        for name in COMPONENTS:getattr(system,name).load_state_dict(z[name],strict=True)
        heads.load_state_dict(z['heads']);optimizer.load_state_dict(z['optimizer']);start=z['step'];elapsed=z['elapsed'];rng.bit_generator.state=z['rng'];torch.set_rng_state(z['torch_rng']);torch.cuda.set_rng_state_all(z['cuda_rng']);del z
        for group in optimizer.param_groups:group['lr']=args.lr
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    def frozen_values(images,offset,bank,model):
        values=[]
        with torch.no_grad():
            for start in range(0,len(images),args.microbatch):
                with torch.autocast('cuda',dtype=torch.bfloat16):values.append(system_profiles(model,images[start:start+args.microbatch],(0,),bank,offset+start,depths=False).float())
        return torch.cat(values)
    def read_teacher(images,offset,bank,model,head):
        def compute():return frozen_values(images,offset,bank,model)
        x=cache.get(images,bank,offset,compute) if model is reference else compute()
        return head(x).detach()
    from review.frozen_cache import Reference
    cache=Reference(args.seed==0 and (FCLASS==0 and args.method in ('scar','bad_teacher','scrub')),args.microbatch,False)
    parent_args=args
    parent_name=args.name
    prefixes={int(k):v for k,v in json.loads(os.getenv("PREFIXES","{}")).items()}
    assert not prefixes or (getattr(args,'method',None)!='scrub' and all(0<t<args.steps for t in prefixes))
    for step in range(start,args.steps):
        optimizer.zero_grad()
        maximum=args.method=='scrub' and step<args.steps//2 and step%2==1
        only_f=args.method=='gradient_ascent' or maximum;only_r=args.method=='retain_ft' or (args.method=='scrub' and not maximum)
        nf=0 if only_r else min(args.forget_batch,len(fi));nr=0 if only_f else args.retain_batch
        chosen=rng.choice(len(fi),nf,replace=False);ids=np.concatenate([fi[chosen],rng.choice(ri,nr,replace=False)])
        if args.method=="sure":ids[-nf:]=rng.choice(domain,nf,replace=False)
        images=augmented_batch(raw,ids,rng);labels=torch.tensor(np.array(ds.targets)[ids],device='cuda')
        if args.method=='scar':
            selected_ood=rng.choice(len(ood),nr,replace=False);ret=torch.stack([ds.transform(default_loader(ood_root/ood[int(i)]['relative_path'])) for i in selected_ood]).cuda();images=torch.cat([images[:nf],ret])
        seeds=rng.integers(100000,100000000,size=1);npred=int(rng.choice([1,2,4])) if args.target_blocks is None else args.target_blocks
        bank=BatchMaskBank(len(images),seeds,npred=npred)
        teacher=bad=None
        if args.method in ('scrub','bad_teacher'):teacher=read_teacher(images,0,bank,reference,teacher_heads)
        if args.method=='bad_teacher':bad=read_teacher(images[:nf],0,bank,bad_reference,bad_heads)
        if args.method=='salun':labels[:nf]=torch.tensor(random_labels[ids[:nf]],device='cuda')
        if args.method=='scar':teacher=read_teacher(images[nf:],nf,bank,reference,teacher_heads)
        if args.method=='scar':
            targets_for_step=[]
            for i in range(3):
                assignment=stats['assignments'][i][chosen]
                targets_for_step.append((stats['means'][i][assignment].cuda(),stats['precision'][i][assignment].cuda()))
        def objective(values):
            logits=heads(values)
            if args.method=="sure":
                u=torch.cat([values[:nf],values[-nf:]])
                reverse=2*u.detach()-u
                z=torch.stack([head(reverse[:,i]).flatten() for i,head in enumerate(heads.domain)],1)
                y=torch.zeros_like(z);y[:nf]=1
                ce=F.cross_entropy(logits[nf:-nf].flatten(0,1),labels[nf:-nf].repeat_interleave(3))
                return ce+F.binary_cross_entropy_with_logits(z,y),{}
            if args.method!='scar':
                loss=torch.stack([combined_objective(args.method,logits[:,i],labels,nf,None if teacher is None else teacher[:,i],None if bad is None else bad[:,i],args.alpha,scrub_max=maximum) for i in range(3)]).mean()
                return loss,{}
            losses=[]
            for i in range(3):
                mean,precision=targets_for_step[i]
                difference=F.normalize(values[:nf,i],dim=-1)-F.normalize(mean,dim=-1)
                forget=torch.einsum('bd,bde,be->b',difference,precision,difference).mean()
                target=teacher[:,i];keep=target.argmax(1)!=FCLASS;target=target[keep].clone()
                if keep.any():target[:,FCLASS]=target.min()
                retain=F.kl_div(F.log_softmax(logits[nf:,i][keep],dim=1),F.log_softmax(target,dim=1),log_target=True,reduction='batchmean') if keep.any() else forget.new_zeros(())
                losses.append(forget+args.distill_weight*retain)
            return torch.stack(losses).mean(),{}
        from review.singlepass import independent_backward
        loss,_=independent_backward(lambda x,offset:system_profiles(system,x,(0,),bank,offset,depths=False),images,objective,args.microbatch,
            context_factory=lambda:torch.autocast('cuda',dtype=torch.bfloat16),objective_parameters=heads.parameters(),with_offsets=True,check=(step==0))
        if mask:
            for name,p in named.items():p.grad.mul_(mask[name])
        component_gradients={name:float(torch.stack([p.grad.norm().square() for p in getattr(system,name).parameters() if p.grad is not None]).sum().sqrt()) for name in COMPONENTS}
        if any(not np.isfinite(v) for v in component_gradients.values()):raise RuntimeError('Baseline produced a nonfinite component gradient')
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step()
        if mask:
            with torch.no_grad():
                for name,p in named.items():
                    p.copy_(torch.where(mask[name],p,restore[name].to(p.device)))
                    for key in ('exp_avg','exp_avg_sq','momentum_buffer'):
                        if key in optimizer.state[p]:optimizer.state[p][key].mul_(mask[name])
        record=dict(step=step+1,loss=float(loss),gradient_norm=float(norm),component_gradient_norms=component_gradients)
        with (out/'loss.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        if (step+1)%10==0:print(json.dumps(record),flush=True)
        if args.checkpoint_every and (step+1)%args.checkpoint_every==0:
            temp=training.with_suffix('.tmp');torch.save(dict(**released_state(system),heads=heads.state_dict(),optimizer=optimizer.state_dict(),step=step+1,elapsed=elapsed+time.perf_counter()-started,
                rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),config=vars(args)),temp);temp.replace(training)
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
                runtime=elapsed+time.perf_counter()-started;weights=out/'whole-jepa.pth.tar';temp=weights.with_suffix('.tmp')
                torch.save(dict(**released_state(system),release_schema='complete-jepa-v1',source_sha256=PRISTINE_HASH),temp);temp.replace(weights);digest=sha256_file(weights)
                np.savez_compressed(out/'deployed_heads.npz',weight=heads.weight.detach().cpu().numpy(),bias=heads.bias.detach().cpu().numpy(),checkpoint_sha256=digest)
                pristine=torch.load(PRISTINE,map_location='cpu',mmap=True,weights_only=False);changes=component_changes(system,pristine);del pristine
                if sha256_file(PRISTINE)!=PRISTINE_HASH:raise RuntimeError('Baseline changed pristine JEPA')
                report=dict(request_class=FCLASS,**vars(args),checkpoint=str(weights),checkpoint_sha256=digest,source_checkpoint_sha256=PRISTINE_HASH,source_commit=source_commit,source_provenance=provenance,
                    model='complete-official-ijepa-vit-huge14',components=list(COMPONENTS),component_changes=changes,unchanged_components=[k for k,v in changes.items() if v['changed_parameters']==0],upstream=UPSTREAM.get(args.method),
                    num_forget=len(fi),num_retain=len(ri),runtime_seconds=runtime,end_to_end_seconds=time.perf_counter()-started_all,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,
                    adaptation='Published objective averaged over context, target and pooled predictor classifiers. All learned native JEPA components and auxiliary heads optimized; direct target gradients. Common pre-deletion heads, masks and calibration data. This is a whole-JEPA objective port, not an author benchmark reproduction.',
                    salun='Exact global top-half accumulated absolute forget-gradient mask over all learned components and heads; inactive weights restored from exact fp32 source, including optimizer states; fixed random replacement labels' if args.method=='salun' else None,
                    scar='Three signed-feature retained Gaussian models (Tukey delta=1), fixed nearest-distribution assignments and calibration-only ImageNet-R OOD distillation' if args.method=='scar' else None,
                    status='optimization_complete_whole_system_accuracy_required')
                report['reference_cache']=dict(hits=cache.hits,misses=cache.misses);write_json(receipt,report);eid='whole-baseline-'+args.name
                if eid not in completed_ids('RESULTS.csv'):
                    append_result('RESULTS.csv',dict(experiment_id=eid,git_commit=source_commit,dataset=args.dataset,model=report['model'],checkpoint_hash=digest,forget_target=FCLASS,seed=args.seed,method=args.method,
                        num_forget_calibration=len(fi),num_retain_calibration=len(ri),edited_layers='all three native JEPA components + task heads',runtime_seconds=runtime,peak_vram=report['peak_vram_mb'],checkpoint_path=str(weights),status='smoke_complete' if args.smoke else 'complete'))
            emit_prefix()
    runtime=elapsed+time.perf_counter()-started;weights=out/'whole-jepa.pth.tar';temp=weights.with_suffix('.tmp')
    torch.save(dict(**released_state(system),release_schema='complete-jepa-v1',source_sha256=PRISTINE_HASH),temp);temp.replace(weights);digest=sha256_file(weights)
    np.savez_compressed(out/'deployed_heads.npz',weight=heads.weight.detach().cpu().numpy(),bias=heads.bias.detach().cpu().numpy(),checkpoint_sha256=digest)
    pristine=torch.load(PRISTINE,map_location='cpu',mmap=True,weights_only=False);changes=component_changes(system,pristine);del pristine
    if sha256_file(PRISTINE)!=PRISTINE_HASH:raise RuntimeError('Baseline changed pristine JEPA')
    report=dict(request_class=FCLASS,**vars(args),checkpoint=str(weights),checkpoint_sha256=digest,source_checkpoint_sha256=PRISTINE_HASH,source_commit=source_commit,source_provenance=provenance,
        model='complete-official-ijepa-vit-huge14',components=list(COMPONENTS),component_changes=changes,unchanged_components=[k for k,v in changes.items() if v['changed_parameters']==0],upstream=UPSTREAM.get(args.method),
        num_forget=len(fi),num_retain=len(ri),runtime_seconds=runtime,end_to_end_seconds=time.perf_counter()-started_all,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,
        adaptation='Published objective averaged over context, target and pooled predictor classifiers. All learned native JEPA components and auxiliary heads optimized; direct target gradients. Common pre-deletion heads, masks and calibration data. This is a whole-JEPA objective port, not an author benchmark reproduction.',
        salun='Exact global top-half accumulated absolute forget-gradient mask over all learned components and heads; inactive weights restored from exact fp32 source, including optimizer states; fixed random replacement labels' if args.method=='salun' else None,
        scar='Three signed-feature retained Gaussian models (Tukey delta=1), fixed nearest-distribution assignments and calibration-only ImageNet-R OOD distillation' if args.method=='scar' else None,
        status='optimization_complete_whole_system_accuracy_required')
    report['reference_cache']=dict(hits=cache.hits,misses=cache.misses);write_json(receipt,report);eid='whole-baseline-'+args.name
    if eid not in completed_ids('RESULTS.csv'):
        append_result('RESULTS.csv',dict(experiment_id=eid,git_commit=source_commit,dataset=args.dataset,model=report['model'],checkpoint_hash=digest,forget_target=FCLASS,seed=args.seed,method=args.method,
            num_forget_calibration=len(fi),num_retain_calibration=len(ri),edited_layers='all three native JEPA components + task heads',runtime_seconds=runtime,peak_vram=report['peak_vram_mb'],checkpoint_path=str(weights),status='smoke_complete' if args.smoke else 'complete'))
    print(json.dumps(report,indent=2))


def run(args):
    out=Path('review_run/models')/args.name;out.mkdir(parents=True,exist_ok=True)
    with (out/'job.lock').open('a') as lock:fcntl.flock(lock,fcntl.LOCK_EX);_run(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--dataset',required=True);p.add_argument('--method',choices=tuple(METHODS)+("sure",),required=True)
    p.add_argument('--steps',type=int,default=100);p.add_argument('--lr',type=float,default=3e-5);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--forget-batch',type=int,default=16);p.add_argument('--retain-batch',type=int,default=128);p.add_argument('--microbatch',type=int,default=4)
    p.add_argument('--alpha',type=float,default=.5);p.add_argument('--distill-weight',type=float,default=5.);p.add_argument('--optimizer',choices=('adamw','adam','sgd'),default='adamw')
    p.add_argument('--target-blocks',type=int,choices=(1,2,4))
    p.add_argument('--weight-decay',type=float,default=.001)
    p.add_argument('--checkpoint-every',type=int,default=100)
    p.add_argument('--resume-from');p.add_argument('--smoke',action='store_true');run(p.parse_args())
