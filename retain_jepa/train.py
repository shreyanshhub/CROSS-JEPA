"""Native masked-prediction JEPA, random initialization and retained images only."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .common import benchmark,random_system,retained_ids,sha256,source_snapshot,write_json


def masked_loss(system,images,contexts,targets):
    from src.masks.utils import apply_masks
    with torch.no_grad():
        target=system.target_encoder(images);target=F.layer_norm(target,(target.shape[-1],));target=apply_masks(target,targets)
    prediction=system.predictor(system.encoder(images,contexts),contexts,targets)
    return F.smooth_l1_loss(prediction,target)


@torch.no_grad()
def update_target(system,momentum):
    for source,target in zip(system.encoder.parameters(),system.target_encoder.parameters()):
        target.mul_(momentum).add_(source.detach(),alpha=1-momentum)


def train(args):
    from cpt_jepa.benchmark_runtime import _IO
    from cpt_jepa.foundation_profiles import BatchMaskBank
    from cpt_jepa.whole_jepa import released_state
    from src.transforms import make_transforms
    from src.utils.schedulers import WarmupCosineSchedule,CosineWDSchedule
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'training-report.json').exists():return
    with (out/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (out/'training-report.json').exists():return
        started=time.perf_counter();torch.set_num_threads(8);torch.manual_seed(20000+args.seed)
        rng=np.random.default_rng(407+args.seed);ds,protocol=benchmark(args.base_root,args.dataset)
        retain=retained_ids(protocol,ds.targets);source_hash=source_snapshot(out)
        torch.cuda.reset_peak_memory_stats();system=random_system(args.seed).train()
        parameters=list(system.encoder.parameters())+list(system.predictor.parameters())
        groups=[]
        for module in [system.encoder,system.predictor]:
            groups.append(dict(params=[p for n,p in module.named_parameters() if p.requires_grad and 'bias' not in n and p.ndim!=1]))
            groups.append(dict(params=[p for n,p in module.named_parameters() if p.requires_grad and ('bias' in n or p.ndim==1)],WD_exclude=True,weight_decay=0.))
        optimizer=torch.optim.AdamW(groups,foreach=False)
        lr_scale=args.batch_size/2048
        scheduler=WarmupCosineSchedule(optimizer,warmup_steps=max(1,round(args.steps*40/300)),start_lr=.0002*lr_scale,
            ref_lr=.001*lr_scale,final_lr=1e-6*lr_scale,T_max=args.steps)
        decay=CosineWDSchedule(optimizer,ref_wd=.04,final_wd=.4,T_max=args.steps)
        transform=make_transforms(crop_size=224,crop_scale=(.3,1.),horizontal_flip=False,color_distortion=False,gaussian_blur=False)
        resume=out/'training-resume.pth.tar';start=0;previous_wall=0.;previous_cuda=0.;previous_peak=0
        if resume.exists():
            saved=torch.load(resume,map_location='cpu',mmap=True,weights_only=False)
            if saved['config']!=vars(args):raise RuntimeError('Reference resume configuration mismatch')
            for name in ['encoder','predictor','target_encoder']:getattr(system,name).load_state_dict(saved[name],strict=True)
            optimizer.load_state_dict(saved['optimizer']);start=saved['step'];previous_wall=saved['optimization_wall_seconds'];previous_cuda=saved['cuda_elapsed_seconds']
            previous_peak=saved['peak_optimization_allocated_bytes']
            rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
            scheduler._step=decay._step=start;del saved
            log=out/'loss.jsonl'
            if log.exists():
                records=[json.loads(line) for line in log.read_text().splitlines()]
                overflow=[r for r in records if r['step']>start]
                if overflow:write_json(out/f'uncommitted-steps-after-{start}.json',overflow)
                log.write_text(''.join(json.dumps(r)+'\n' for r in records if r['step']<=start))
        startup_peak=torch.cuda.max_memory_allocated();torch.cuda.reset_peak_memory_stats();loop_started=time.perf_counter();cuda_seconds=0.
        for step in range(start,args.steps):
            ids=rng.choice(retain,args.batch_size,replace=False)
            if any(ds.targets[int(i)]==0 for i in ids):raise RuntimeError('Forgotten image entered reference optimization')
            images=torch.stack([transform(image) for image in _IO.map(ds.load_image,ids)]).cuda()
            bank=BatchMaskBank(len(images),[int(rng.integers(100000,100000000))],npred=4)
            lr=scheduler.step();wd=decay.step();optimizer.zero_grad(set_to_none=True);loss_value=images.new_zeros(())
            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record()
            for offset in range(0,len(images),args.microbatch):
                chunk=images[offset:offset+args.microbatch];contexts,targets=bank.get(0,len(chunk),images.device,offset)
                with torch.autocast('cuda',dtype=torch.bfloat16):loss=masked_loss(system,chunk,contexts,targets)*(len(chunk)/len(images))
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite from-scratch JEPA loss')
                loss.backward();loss_value+=loss.detach()
            norm=torch.nn.utils.clip_grad_norm_(parameters,float('inf'),error_if_nonfinite=True)
            if any(p.grad is not None for p in system.target_encoder.parameters()):raise RuntimeError('Native target must use EMA, not gradients')
            optimizer.step();momentum=.996+(1-.996)*(step/args.steps);update_target(system,momentum)
            end.record();torch.cuda.synchronize();cuda_seconds+=begin.elapsed_time(end)/1000
            record=dict(step=step+1,loss=float(loss_value),gradient_norm=float(norm),lr=lr,weight_decay=wd,target_momentum=momentum,
                num_retain_images=len(ids),num_forget_images=0,training_ids=ids.tolist())
            with (out/'loss.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            if (step+1)%10==0:print(json.dumps({k:v for k,v in record.items() if k!='training_ids'}),flush=True)
            if (step+1)%100==0 or step+1==args.steps:
                temporary=resume.with_suffix('.tmp')
                torch.save(dict(**released_state(system),optimizer=optimizer.state_dict(),step=step+1,config=vars(args),
                    numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                    optimization_wall_seconds=previous_wall+time.perf_counter()-loop_started,cuda_elapsed_seconds=previous_cuda+cuda_seconds,
                    peak_optimization_allocated_bytes=max(previous_peak,torch.cuda.max_memory_allocated())),temporary)
                temporary.replace(resume)
        optimization=previous_wall+time.perf_counter()-loop_started;peak=max(previous_peak,torch.cuda.max_memory_allocated())
        checkpoint=out/'whole-jepa.pth.tar';temporary=checkpoint.with_suffix('.tmp')
        torch.save(dict(**released_state(system),reference_schema='benchmark-retain-only-from-scratch-v1',initialization_seed=args.seed,source_checkpoint=None),temporary);temporary.replace(checkpoint)
        report=dict(**vars(args),status='complete_budgeted_from_scratch_training',checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
            source_code_sha256=source_hash,initialization='Random ViT-H/14 and depth12-width384 predictor; target copied from random context encoder',
            pretrained_weights_used=False,forget_training_images=0,training_population=len(retain),images_presented=args.steps*args.batch_size,
            objective='Native I-JEPA SmoothL1 masked prediction with normalized target tokens and EMA target; no supervised task head',
            budget_scope='1000-update benchmark-level reference; not converged training or an exact ImageNet deletion oracle',
            architecture='Complete ViT-H/14, 224 pixels, depth12-width384 predictor, EMA target',
            optimization_wall_seconds=optimization,end_to_end_training_seconds=time.perf_counter()-started,
            cuda_step_elapsed_seconds=previous_cuda+cuda_seconds,cuda_time_scope='CUDA event intervals include stream idle time during host dispatch; not summed kernel-active time',
            peak_optimization_allocated_MiB=peak/2**20,peak_whole_training_allocated_MiB=max(startup_peak,peak)/2**20,
            mask_spec=dict(context_scale=[.85,1.],target_scale=[.15,.2],target_blocks=4,families=1,overlap=False),
            recipe_adaptation='Official 300-epoch source hyperparameters compressed to a fixed update budget; learning rates scaled by effective batch/2048; no BF16 gradient scaler')
        write_json(out/'training-report.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-root',default='/workspace');p.add_argument('--dataset',choices=['tinyimagenet','food101','sun397'],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=1000);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--microbatch',type=int,default=2);p.add_argument('--output',required=True)
    train(p.parse_args())
