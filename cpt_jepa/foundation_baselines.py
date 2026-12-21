"""Published-objective ports on one JEPA encoder/head and common data protocol.

Backbone, optimizer and update schedules are adaptations, not reproductions of
the authors' benchmark configurations. Exact adaptations are saved in receipts.
"""
import argparse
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

from .benchmark_runtime import load_benchmark,augmented_batch
from .benchmark_classification import embeddings
from .decouple_study import write_json
from .foundation_runtime import load_models,PRISTINE_HASH,PRISTINE
from .gradient_cache import cached_profile_backward
from .research_baselines import teacher_kl
from .scar_baseline import shrunk_correlation,mahalanobis
from .upstream import sha256_file,git_commit

METHODS=('retain_ft','gradient_ascent','neggrad_plus','scrub','bad_teacher','salun','scar')
UPSTREAM={'scrub':('third_party/SCRUB','98ffb1196ffbec2665092598c13ad3b6ec3d095d'),
 'bad_teacher':('third_party/BadTeacher','f1aa988f71cccf1be6d50e0c6f7b2b905e4c9126'),
 'salun':('third_party/SalUn','a6e89fd17ff737c24c6aa16c9574469a234ffd91'),
 'scar':('third_party/SCAR','280ceaebd69e81f1619cf627950bb7b95e0104aa')}


def combined_objective(method,student,labels,nf,teacher=None,bad=None,alpha=.5,temperature=4.,scrub_max=False):
    if method=='retain_ft':return F.cross_entropy(student,labels)
    if method=='gradient_ascent':return -F.cross_entropy(student,labels)
    if method=='neggrad_plus':return alpha*F.cross_entropy(student[nf:],labels[nf:])-(1-alpha)*F.cross_entropy(student[:nf],labels[:nf])
    if method=='scrub':return -teacher_kl(student,teacher,temperature) if scrub_max else F.cross_entropy(student,labels)+teacher_kl(student,teacher,temperature)
    if method=='bad_teacher':
        target=F.softmax(teacher,dim=1);target[:nf]=F.softmax(bad,dim=1)
        # Author implementation uses default elementwise-mean KL, not batchmean.
        return F.kl_div(F.log_softmax(student,dim=1),target,reduction='mean')
    if method=='salun':return F.cross_entropy(student,labels)
    raise ValueError(method)


def saliency_mask(encoder,head,ds,forget,out,microbatch):
    path=out/'saliency.pth.tar'
    if path.exists():return torch.load(path,map_location='cuda',weights_only=False)['mask']
    encoder.zero_grad();head.zero_grad()
    parameters={'encoder.'+k:p for k,p in encoder.named_parameters() if p.requires_grad}
    parameters.update({'head.'+k:p for k,p in head.named_parameters() if p.requires_grad})
    for offset in range(0,len(forget),microbatch):
        ids=forget[offset:offset+microbatch];images=torch.stack([ds[int(i)][0] for i in ids]).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):values=encoder(images).mean(1)
        # Sum batch-mean ascent gradients, matching the author's accumulation.
        loss=-F.cross_entropy(head(values.float()),torch.zeros(len(ids),device='cuda',dtype=torch.long));loss.backward()
    flat=np.concatenate([p.grad.detach().abs().cpu().numpy().ravel() for p in parameters.values()])
    keep=len(flat)//2;index=len(flat)-keep;flat.partition(index);threshold=float(flat[index]);del flat
    greater=sum(int((p.grad.abs()>threshold).sum()) for p in parameters.values());ties=keep-greater;mask={}
    for name,p in parameters.items():
        values=p.grad.detach().abs();selected=values>threshold
        if ties:
            equal=(values.flatten()==threshold).nonzero().flatten();n=min(ties,len(equal));selected.flatten()[equal[:n]]=True;ties-=n
        mask[name]=selected
    if ties:raise RuntimeError('SalUn exact top-half tie allocation failed')
    torch.save(dict(mask={k:v.cpu() for k,v in mask.items()},threshold=threshold,selected_count=keep,source_sha256=PRISTINE_HASH),path)
    encoder.zero_grad();head.zero_grad();return mask


def scar_statistics(encoder,ds,protocol,dataset):
    out=Path('artifacts/benchmark_source')/dataset;out.mkdir(parents=True,exist_ok=True);path=out/'scar-statistics.pth.tar'
    with (out/'statistics.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            saved=torch.load(path,map_location='cuda',weights_only=False)
            if saved['source_sha256']!=PRISTINE_HASH:raise RuntimeError('SCAR statistic source mismatch')
            return saved
        ids=protocol['splits']['calibration'];x=embeddings(encoder,ds,ids,out/'cache-calibration',PRISTINE_HASH)
        y=np.array(ds.targets)[ids];means=[];precision=[]
        for cls in sorted(set(y)-{0}):
            group=torch.tensor(x[y==cls],device='cuda');means.append(group.mean(0))
            precision.append(torch.linalg.pinv(shrunk_correlation(torch.cov(group.T))))
        means=torch.stack(means);precision=torch.stack(precision);forget_ids=np.array(ids)[y==0]
        assignments=mahalanobis(torch.tensor(x[y==0],device='cuda'),means,precision).argmin(1)
        saved=dict(means=means,precision=precision,assignments=assignments,forget_ids=forget_ids.tolist(),source_sha256=PRISTINE_HASH)
        torch.save({k:v.cpu() if torch.is_tensor(v) else v for k,v in saved.items()},path);return saved


def run(args):
    out=Path('results/foundation_baselines')/args.name;out.mkdir(parents=True,exist_ok=True)
    receipt=out/('smoke.json' if args.smoke else 'report.json')
    if receipt.exists():print(receipt.read_text());return
    torch.set_num_threads(8);torch.manual_seed(args.seed);rng=np.random.default_rng(61+args.seed);started_all=time.perf_counter();source_commit=git_commit()
    ds,raw,protocol=load_benchmark(args.dataset);split=protocol['splits'];encoder,predictor,metadata=load_models('original');del predictor
    headfile=Path('results/foundation_audit/original/native_head.npz') if args.dataset=='cifar100' else Path('results/benchmark_classification')/(args.dataset+'-original')/'fresh_head.npz'
    source=np.load(headfile)
    if source['checkpoint_sha256'].item()!=PRISTINE_HASH:raise RuntimeError('Auxiliary source-head provenance mismatch')
    head=nn.Linear(source['weight'].shape[1],len(source['bias'])).cuda()
    with torch.no_grad():head.weight.copy_(torch.tensor(source['weight'],device='cuda'));head.bias.copy_(torch.tensor(source['bias'],device='cuda'))
    teacher=copy.deepcopy(encoder).eval();teacher_head=copy.deepcopy(head).eval()
    for module in (teacher,teacher_head):
        for p in module.parameters():p.requires_grad=False
    if args.dataset=='cifar100':
        excluded=set(split['probe']+split['validation']+split['anchors']);eligible=[i for i in range(len(ds)) if i not in excluded]
    else:eligible=split['calibration']
    fi=np.array([i for i in eligible if ds.targets[i]==0]);ri=np.array([i for i in eligible if ds.targets[i]!=0])
    named={'encoder.'+k:p for k,p in encoder.named_parameters() if p.requires_grad};named.update({'head.'+k:p for k,p in head.named_parameters()})
    parameters=list(named.values());mask=None;references=None;bad_encoder=bad_head=None;stats=None;surrogate=None
    if args.method=='salun':
        mask=saliency_mask(encoder,head,ds,fi,out,args.microbatch)
        references={'encoder.'+k:p for k,p in teacher.named_parameters()};references.update({'head.'+k:p for k,p in teacher_head.named_parameters()})
        random_labels=rng.integers(0,len(source['bias']),size=len(ds))
    if args.method=='bad_teacher':
        bad_encoder,bad_predictor,_=load_models('results/foundation_probe/untrained-vith-s1729/untrained-encoder.pth.tar');del bad_predictor
        bad_head=nn.Linear(source['weight'].shape[1],len(source['bias'])).cuda()
        for module in (bad_encoder,bad_head):
            for p in module.parameters():p.requires_grad=False
    if args.method=='scar':
        statistics_protocol=copy.deepcopy(protocol);statistics_protocol['splits']['calibration']=eligible
        stats=scar_statistics(teacher,ds,statistics_protocol,args.dataset);fi=np.array(stats['forget_ids'])
        manifest=json.loads(Path('artifacts/data/external-splits-v1.json').read_text())
        surrogate=[row for row in manifest['images'] if row['dataset']=='imagenet-r' and row['role']=='unlearning_calibration']
        root=Path(manifest['source_roots']['imagenet_r'])
    # Common AdamW convention is adapted for these ViT-H ports. Author optimizer
    # differences and source-data access remain explicit in the receipt.
    if args.optimizer=='sgd':optimizer=torch.optim.SGD(parameters,lr=args.lr,momentum=.9,weight_decay=.001)
    elif args.optimizer=='adam':optimizer=torch.optim.Adam(parameters,lr=args.lr,weight_decay=.001)
    else:optimizer=torch.optim.AdamW(parameters,lr=args.lr,weight_decay=.001)
    checkpoint=out/'latest.pth.tar';start=0;elapsed=0.;resume=checkpoint if checkpoint.exists() else (Path(args.resume_from) if args.resume_from else None)
    if resume:
        saved=torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
        if any(saved['config'].get(k,'adamw' if k=='optimizer' else None)!=getattr(args,k) for k in ('dataset','method','optimizer')):raise RuntimeError('Baseline continuation protocol mismatch')
        encoder.load_state_dict(saved['encoder']);head.load_state_dict(saved['head']);optimizer.load_state_dict(saved['optimizer']);start=saved['step']
        for group in optimizer.param_groups:group['lr']=args.lr
        rng.bit_generator.state=saved['rng'];torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);elapsed=saved['elapsed'];del saved
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    def teacher_features(images,model):
        chunks=[]
        with torch.no_grad():
            for chunk in images.split(args.microbatch):
                with torch.autocast('cuda',dtype=torch.bfloat16):chunks.append(model(chunk).mean(1).float())
        return torch.cat(chunks)
    for step in range(start,args.steps):
        scrub_max=args.method=='scrub' and step<args.steps//2 and step%2==1
        only_f=args.method=='gradient_ascent' or scrub_max
        only_r=args.method=='retain_ft' or (args.method=='scrub' and not scrub_max)
        nf=0 if only_r else min(args.forget_batch,len(fi));nr=0 if only_f else args.retain_batch
        selected=rng.choice(len(fi),nf,replace=False);f=fi[selected];r=rng.choice(ri,nr,replace=False);ids=np.concatenate([f,r])
        images=augmented_batch(raw,ids,rng);labels=torch.tensor(np.array(ds.targets)[ids],device='cuda')
        target=None;bad=None
        if args.method in ('scrub','bad_teacher'):target=teacher_head(teacher_features(images,teacher)).detach()
        if args.method=='bad_teacher':bad=bad_head(teacher_features(images[:nf],bad_encoder)).detach()
        if args.method=='salun':labels[:nf]=torch.tensor(random_labels[f],device='cuda')
        if args.method=='scar':
            # OOD transforms use the same 224 clean evaluation geometry; only
            # calibration-role images from the frozen external manifest enter.
            ood=rng.choice(len(surrogate),nr,replace=False)
            retain=torch.stack([ds.transform(default_loader(root/surrogate[int(i)]['relative_path'])) for i in ood]).cuda()
            images=torch.cat([images[:nf],retain]);target=teacher_head(teacher_features(retain,teacher)).detach();keep=target.argmax(1)!=0
            target=target[keep].clone()
            if keep.any():target[:,0]=target.min()
        def objective(values):
            logits=head(values)
            if args.method=='scar':
                distance=mahalanobis(values[:nf],stats['means'],stats['precision'])
                forget=distance[torch.arange(nf,device='cuda'),stats['assignments'][selected]].mean()
                retain=F.kl_div(F.log_softmax(logits[nf:][keep],dim=1),F.log_softmax(target,dim=1),log_target=True,reduction='batchmean') if keep.any() else forget.new_zeros(())
                return forget+args.distill_weight*retain,dict(forget_loss=float(forget.detach()),retain_loss=float(retain.detach()))
            return combined_objective(args.method,logits,labels,nf,target,bad,args.alpha,scrub_max=scrub_max),{}
        optimizer.zero_grad();loss,parts=cached_profile_backward(lambda x:encoder(x).mean(1),images,objective,args.microbatch,
                    context_factory=lambda:torch.autocast('cuda',dtype=torch.bfloat16),objective_parameters=head.parameters())
        if mask:
            for name,p in named.items():p.grad.mul_(mask[name])
        gradient_norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step()
        if mask:
            with torch.no_grad():
                for name,p in named.items():
                    p.copy_(torch.where(mask[name],p,references[name]));state=optimizer.state[p]
                    for key in ('exp_avg','exp_avg_sq','momentum_buffer'):
                        if key in state:state[key].mul_(mask[name])
        record=dict(step=step+1,loss=float(loss),gradient_norm=float(gradient_norm),**parts)
        with (out/'loss.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
        if (step+1)%10==0:print(json.dumps(record),flush=True)
        if (step+1)%25==0 or step+1==args.steps:
            temporary=checkpoint.with_suffix('.tmp');torch.save(dict(encoder=encoder.state_dict(),head=head.state_dict(),optimizer=optimizer.state_dict(),step=step+1,
                rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),elapsed=elapsed+time.perf_counter()-started,config=vars(args)),temporary);temporary.replace(checkpoint)
    optimization_runtime=elapsed+time.perf_counter()-started
    digest=sha256_file(checkpoint);np.savez_compressed(out/'deployed_head.npz',weight=head.weight.detach().cpu().numpy(),bias=head.bias.detach().cpu().numpy(),checkpoint_sha256=digest)
    if sha256_file(PRISTINE)!=PRISTINE_HASH:raise RuntimeError('Original encoder changed')
    report=dict(**vars(args),checkpoint=str(checkpoint),checkpoint_sha256=digest,source_checkpoint_sha256=PRISTINE_HASH,source_commit=source_commit,
        num_forget=len(fi),num_retain=len(ri),head_trainable=True,num_classes=len(source['bias']),model='official-ijepa-vit-huge14',upstream=UPSTREAM.get(args.method),
        optimization_runtime_seconds=optimization_runtime,end_to_end_seconds=time.perf_counter()-started_all,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,
        adaptation='Published objective port: official JEPA ViT-H mean-pooled features plus common source supervised head; explicit optimizer, clipped gradients, eval-mode deterministic backbone, update budget and balanced minibatches. Not an author benchmark reproduction.',
        scar_adaptation='Signed embeddings use supported Tukey delta=1; source calibration retained distributions, frozen nearest assignment, ImageNet-R calibration-role OOD distillation' if args.method=='scar' else None,
        salun_adaptation='Exact global top-50-percent absolute accumulated forget-gradient mask; fixed per-image random replacement labels including original class; masked coordinates and AdamW states restored exactly' if args.method=='salun' else None,
        status='optimization_complete_classification_required')
    write_json(receipt,report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--dataset',default='cifar100');p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--steps',type=int,default=100);p.add_argument('--lr',type=float,default=3e-5);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--forget-batch',type=int,default=32);p.add_argument('--retain-batch',type=int,default=128);p.add_argument('--microbatch',type=int,default=16)
    p.add_argument('--alpha',type=float,default=.5);p.add_argument('--distill-weight',type=float,default=5.);p.add_argument('--smoke',action='store_true')
    p.add_argument('--optimizer',choices=('adamw','sgd','adam'),default='adamw');p.add_argument('--resume-from');run(p.parse_args())
