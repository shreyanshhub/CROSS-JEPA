"""SCAR class-removal objective port for signed JEPA features; see protocol."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms

from .controlled_eval import IndexedDataset,evaluation_datasets
from .controlled_train import TrainConfig,build_models
from .decouple_study import PATHS,ROOT,write_json
from .mask_revoke import evaluate,features
from .state import append_result,completed_ids
from .upstream import sha256_file,git_commit


def shrunk_correlation(covariance):
    # The author implementation applies this shrinkage twice, then normalizes
    # the covariance to correlation. Delta=1 is required for signed JEPA values.
    eye=torch.eye(len(covariance),device=covariance.device)
    for _ in range(2):
        off=covariance.clone();off.fill_diagonal_(0)
        mask=off!=0
        average=off[mask].mean() if mask.any() else off.new_zeros(())
        covariance=covariance+3*eye*covariance.diag().mean()+3*(1-eye)*average
    scale=covariance.diag().clamp_min(1e-8).sqrt()
    return covariance/(scale[:,None]*scale[None,:])


def mahalanobis(values,means,precision):
    difference=F.normalize(values.float(),dim=-1)[:,None]-F.normalize(means.float(),dim=-1)[None]
    return torch.einsum('bcd,cde,bce->bc',difference,precision,difference)


def run(args):
    out=Path('results/scar_baseline')/args.name
    if (out/'report.json').exists():print((out/'report.json').read_text());return
    out.mkdir(parents=True,exist_ok=True);source_commit=git_commit();torch.set_num_threads(8);torch.manual_seed(args.seed)
    source=torch.load(PATHS['original'],map_location='cpu',weights_only=False)
    encoder,predictor,target=build_models(TrainConfig(**source['config']),torch.device('cuda'));del target
    encoder.load_state_dict(source['encoder']);predictor.load_state_dict(source['predictor']);encoder.eval();predictor.eval()
    for p in predictor.parameters():p.requires_grad=False
    teacher=copy.deepcopy(encoder).eval()
    for p in teacher.parameters():p.requires_grad=False
    ds,_=evaluation_datasets('data/raw');protocol=json.loads((ROOT/'protocol.json').read_text());split=protocol['splits']
    tx,y,_=features(encoder,predictor,ds,split['probe'])
    linear=LogisticRegression(C=1,max_iter=3000,random_state=0).fit(tx,y)
    head=nn.Linear(384,100).cuda()
    with torch.no_grad():head.weight.copy_(torch.tensor(linear.coef_,device='cuda'));head.bias.copy_(torch.tensor(linear.intercept_,device='cuda'))
    teacher_head=copy.deepcopy(head).eval()
    for p in teacher_head.parameters():p.requires_grad=False
    excluded=set(split['probe']+split['validation']+split['anchors'])
    fi=np.array([i for i,c in enumerate(ds.targets) if c==0 and i not in excluded])
    ri=np.array([i for i,c in enumerate(ds.targets) if c!=0 and i not in excluded])
    stats=out/'statistics.pth.tar'
    started=time.perf_counter()
    if stats.exists():
        saved=torch.load(stats,map_location='cuda',weights_only=False);means=saved['means'];precision=saved['precision'];assignments=saved['assignments']
    else:
        values=[];labels=[]
        with torch.inference_mode():
            for images,lab,_ids in DataLoader(IndexedDataset(ds,ri.tolist()),batch_size=256,num_workers=4):
                values.append(encoder(images.cuda()).mean(1).float().cpu());labels.append(lab)
        values=torch.cat(values).cuda();labels=torch.cat(labels).cuda();means=[];precision=[]
        for cls in range(1,100):
            group=values[labels==cls];means.append(group.mean(0));precision.append(torch.linalg.pinv(shrunk_correlation(torch.cov(group.T))))
        means=torch.stack(means);precision=torch.stack(precision);del values
        with torch.inference_mode():
            f=torch.stack([ds[int(i)][0] for i in fi]).cuda()
            assignments=mahalanobis(encoder(f).mean(1),means,precision).argmin(1)
        torch.save(dict(means=means,precision=precision,assignments=assignments),stats)
    transform=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor(),
                                  transforms.Normalize((.5071,.4867,.4408),(.2675,.2565,.2761))])
    surrogate=datasets.ImageFolder('/home-data/imagenet-r',transform=transform)
    rng=np.random.default_rng(705+args.seed)
    surrogate_ids=rng.choice(len(surrogate),10000,replace=False)
    parameters=list(encoder.parameters())+list(head.parameters())
    optimizer=torch.optim.Adam(parameters,lr=args.lr,weight_decay=.001)
    latest=out/'latest.pth.tar';start=0;elapsed=0.
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False);encoder.load_state_dict(saved['encoder']);head.load_state_dict(saved['head']);optimizer.load_state_dict(saved['optimizer'])
        start=saved['step'];rng.bit_generator.state=saved['rng'];torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);elapsed=saved['elapsed']
    torch.cuda.reset_peak_memory_stats()
    for step in range(start,args.steps):
        selected=rng.choice(len(fi),32,replace=False)
        forget=torch.stack([ds[int(fi[i])][0] for i in selected]).cuda()
        retain=torch.stack([surrogate[int(i)][0] for i in rng.choice(surrogate_ids,64,replace=False)]).cuda()
        distance=mahalanobis(encoder(forget).mean(1),means,precision)
        loss_f=distance[torch.arange(len(forget),device='cuda'),assignments[selected]].mean()
        with torch.no_grad():
            logits=teacher_head(teacher(retain).mean(1));keep=logits.argmax(1)!=0
            logits=logits[keep].clone()
            if keep.any():logits[:,0]=logits.min()
        student=head(encoder(retain).mean(1))[keep]
        loss_r=F.kl_div(F.log_softmax(student,dim=1),F.log_softmax(logits,dim=1),log_target=True,reduction='batchmean') if keep.any() else loss_f.new_zeros(())
        loss=loss_f+args.distill_weight*loss_r
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite SCAR port objective')
        optimizer.zero_grad();loss.backward();optimizer.step()
        if (step+1)%100==0 or step+1==args.steps:
            print(json.dumps(dict(step=step+1,forget_loss=float(loss_f.detach()),distill_loss=float(loss_r.detach()))),flush=True)
            temporary=latest.with_suffix('.tmp');torch.save(dict(encoder=encoder.state_dict(),head=head.state_dict(),optimizer=optimizer.state_dict(),step=step+1,rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),elapsed=elapsed+time.perf_counter()-started),temporary);temporary.replace(latest)
    if args.smoke:write_json(out/'smoke.json',dict(steps=args.steps,seconds=time.perf_counter()-started));return
    recovery=evaluate(encoder,predictor,ds,split,protocol['neighbor_classes'])
    checkpoint=out/'edited.pth.tar';torch.save(dict(encoder=encoder.state_dict()),checkpoint)
    report=dict(name=args.name,checkpoint=str(checkpoint),checkpoint_sha256=sha256_file(checkpoint),source_commit=source_commit,
        method='SCAR class-removal objective port',upstream_commit='280ceaebd69e81f1619cf627950bb7b95e0104aa',steps=args.steps,lr=args.lr,seed=args.seed,
        distill_weight=args.distill_weight,delta=1.,gamma1=3.,gamma2=3.,temperature=1.,num_forget=len(fi),num_retain_prototype=len(ri),num_ood=10000,
        adaptation='Signed JEPA features require supported Tukey delta=1. Fixed per-image nearest retained distribution; ImageNet-R surrogate, no CIFAR retain images in optimization; adapted backbone and training schedule, not author benchmark reproduction.',
        recovery=recovery,runtime_seconds=elapsed+time.perf_counter()-started,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20)
    write_json(out/'report.json',report)
    if args.name not in completed_ids('RESULTS.csv'):
        append_result('RESULTS.csv',dict(experiment_id=args.name,git_commit=source_commit,dataset='cifar100-validation',model='vit_small-jepa-vicreg',checkpoint_hash=report['checkpoint_sha256'],
            forget_target=0,seed=args.seed,method='SCAR-objective-port',linear_recovery=recovery['linear']['forget'],mlp_recovery=recovery['mlp']['forget'],knn_recovery=recovery['knn']['forget'],
            retain_accuracy=recovery['linear']['retain'],neighbor_accuracy=recovery['linear']['neighbor'],checkpoint_path=str(checkpoint),status='complete'))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',required=True);parser.add_argument('--steps',type=int,default=4000)
    parser.add_argument('--lr',type=float,default=3e-5);parser.add_argument('--distill-weight',type=float,default=5.);parser.add_argument('--seed',type=int,default=0);parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args())
