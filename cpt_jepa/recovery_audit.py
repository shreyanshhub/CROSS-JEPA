"""Independent held-out recovery battery for source, oracle and edited encoders."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader

from .controlled_eval import IndexedDataset, evaluation_datasets
from .controlled_train import TrainConfig, build_models
from .decouple_study import PATHS, ROOT, write_json
from .mask_revoke import features, metrics
from .upstream import git_commit, sha256_file


def fewshot(y,count,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y==c),count,replace=False) for c in range(100)])


def train_attack(tx,ty,vx,vy,neighbors,seed=0,epochs=100,initial=None,return_prediction=False):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(tx.shape[1],256),nn.GELU(),nn.Linear(256,100)).cuda() if initial is None else copy.deepcopy(initial).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    tx=torch.tensor(tx,device='cuda');ty=torch.tensor(ty,device='cuda')
    for _ in range(epochs):
        order=torch.randperm(len(tx),device='cuda')
        for batch in order.split(256):
            optimizer.zero_grad();loss=F.cross_entropy(model(tx[batch]),ty[batch]);loss.backward();optimizer.step()
    with torch.no_grad():prediction=model(torch.tensor(vx,device='cuda')).argmax(1).cpu().numpy()
    result=metrics(prediction,vy,neighbors)
    return (result,prediction) if return_prediction else result


def binary_attack(tx,y,vx,vy,seed,return_scores=False):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    mean=tx.mean(0);std=tx.std(0).clip(.01)
    tx=(tx-mean)/std;vx=(vx-mean)/std
    classifier=nn.Sequential(nn.Linear(tx.shape[1],256),nn.GELU(),nn.Linear(256,1)).cuda()
    optimizer=torch.optim.AdamW(classifier.parameters(),lr=.001,weight_decay=.01)
    ids0=np.flatnonzero(y==0);ids1=np.flatnonzero(y!=0)
    all_x=torch.tensor(tx,device='cuda')
    for _ in range(300):
        indices=np.concatenate([rng.choice(ids0,32),rng.choice(ids1,32)])
        target=torch.cat([torch.ones(32,1),torch.zeros(32,1)]).cuda()
        optimizer.zero_grad();loss=F.binary_cross_entropy_with_logits(classifier(all_x[indices]),target);loss.backward();optimizer.step()
    with torch.no_grad():score=classifier(torch.tensor(vx,device='cuda')).squeeze().cpu().numpy()
    auc=float(roc_auc_score(vy==0,score))
    return (auc,score) if return_scores else auc


@torch.inference_mode()
def layer_features(encoder,ds,ids):
    result={str(i):[] for i in (3,7,11)};handles=[]
    for i in (3,7,11):
        def hook(_module,_input,output,key=str(i)):result[key].append(output.mean(1).cpu().numpy())
        handles.append(encoder.blocks[i].register_forward_hook(hook))
    try:
        for images,_labels,_ids in DataLoader(IndexedDataset(ds,ids),batch_size=128,num_workers=4):encoder(images.cuda())
    finally:
        for handle in handles:handle.remove()
    return {key:np.concatenate(value) for key,value in result.items()}


def repair_lastblock(args):
    original_receipt=Path('results/recovery_audit')/args.name/'report.json'
    destination=original_receipt.parent.with_name(args.name+'-own-head')/'report.json'
    if destination.exists():print(destination.read_text());return
    previous=json.loads(original_receipt.read_text())
    torch.set_num_threads(8);torch.manual_seed(404)
    source=torch.load(PATHS['original'],map_location='cpu',weights_only=False)
    actual_path=PATHS.get(args.checkpoint,args.checkpoint)
    state=torch.load(actual_path,map_location='cpu',weights_only=False)
    encoder,predictor,target=build_models(TrainConfig(**source['config']),torch.device('cuda'));del target
    encoder.load_state_dict(state['encoder']);predictor.load_state_dict(state.get('predictor',source['predictor']))
    encoder.eval();predictor.eval()
    protocol=json.loads((ROOT/'protocol.json').read_text());split=protocol['splits'];neighbors=protocol['neighbor_classes']
    ds,_=evaluation_datasets('data/raw')
    tx,y,_multi=features(encoder,predictor,ds,split['probe'])
    linear=LogisticRegression(C=1,max_iter=300,random_state=0).fit(tx,y)
    head=nn.Linear(384,100).cuda()
    with torch.no_grad():head.weight.copy_(torch.tensor(linear.coef_,device='cuda'));head.bias.copy_(torch.tensor(linear.intercept_,device='cuda'))
    for p in encoder.parameters():p.requires_grad=False
    for p in encoder.blocks[-1].parameters():p.requires_grad=True
    optimizer=torch.optim.AdamW(list(encoder.blocks[-1].parameters())+list(head.parameters()),lr=1e-4,weight_decay=.01)
    ids=np.array(split['probe'])[fewshot(y,20,404)]
    loader=DataLoader(IndexedDataset(ds,ids.tolist()),batch_size=128,shuffle=True,num_workers=4,generator=torch.Generator().manual_seed(404))
    corrected={};vy=np.array(ds.targets)[split['validation']]
    for epoch in range(5):
        for images,labels,_ in loader:
            optimizer.zero_grad();loss=F.cross_entropy(head(encoder(images.cuda()).mean(1)),labels.cuda());loss.backward();optimizer.step()
        with torch.inference_mode():
            predictions=[]
            for images,_labels,_ in DataLoader(IndexedDataset(ds,split['validation']),batch_size=128,num_workers=4):
                predictions.append(head(encoder(images.cuda()).mean(1)).argmax(1).cpu().numpy())
        corrected[str(epoch+1)]=metrics(np.concatenate(predictions),vy,neighbors)
    previous['original_head_fine_tuning']=previous['fine_tuning'];previous['fine_tuning']=corrected
    previous['repair_reason']='Independent oracle coordinates made the original-model classifier a poor attack initialization. Added model-native supervised head; prior result preserved.'
    previous['maximum_recovery']=max(previous['maximum_recovery'],max(r['forget'] for r in corrected.values()))
    write_json(destination,previous);print(json.dumps(corrected,indent=2))


def run(args):
    out=Path('results/recovery_audit')/args.name;receipt=out/'report.json'
    if receipt.exists():print(receipt.read_text());return
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8);torch.manual_seed(0)
    source=torch.load(PATHS['original'],map_location='cpu',weights_only=False)
    actual_path=PATHS.get(args.checkpoint,args.checkpoint)
    state=torch.load(actual_path,map_location='cpu',weights_only=False)
    encoder,predictor,target=build_models(TrainConfig(**source['config']),torch.device('cuda'));del target
    encoder.load_state_dict(state['encoder']);predictor.load_state_dict(state.get('predictor',source['predictor']))
    encoder.eval();predictor.eval()
    for p in predictor.parameters():p.requires_grad=False
    protocol=json.loads((ROOT/'protocol.json').read_text());split=protocol['splits'];neighbors=protocol['neighbor_classes']
    ds,_test=evaluation_datasets('data/raw')
    tx,y,mx=features(encoder,predictor,ds,split['probe'],families=(6,7))
    vx,vy,mv=features(encoder,predictor,ds,split['validation'],families=(6,7))
    result=dict(name=args.name,checkpoint=actual_path,checkpoint_sha256=sha256_file(actual_path),
                source_commit=git_commit(),num_probe_examples=len(tx),num_validation_examples=len(vx),
                mask_families=[6,7],fewshot={},nonlinear={},binary={},layerwise={},fine_tuning={})
    for shots in (1,5,10,20):
        attack_results=[]
        for seed in (101,202,303):
            selected=fewshot(y,shots,seed)
            attack=LogisticRegression(C=1,max_iter=300,random_state=seed).fit(tx[selected],y[selected])
            attack_results.append(metrics(attack.predict(vx),vy,neighbors))
        result['fewshot'][str(shots)]=attack_results
    for seed in (101,202,303):
        result['nonlinear'][str(seed)]=train_attack(tx,y,vx,vy,neighbors,seed)
        result['binary'][str(seed)]=dict(full_mlp_auroc=binary_attack(tx,y,vx,vy,seed),joint_mlp_auroc=binary_attack(mx,y,mv,vy,seed))
    # A nonlinear kernel decoder independent of the training kernel family.
    selected=np.concatenate([np.flatnonzero(y==0),np.flatnonzero(y!=0)[::5]])
    mean=tx[selected].mean(0);std=tx[selected].std(0).clip(.01)
    svm=SVC(C=1,kernel='rbf',gamma='scale',class_weight='balanced').fit((tx[selected]-mean)/std,y[selected]==0)
    result['rbf_svm_auroc']=float(roc_auc_score(vy==0,svm.decision_function((vx-mean)/std)))
    lh=layer_features(encoder,ds,split['probe']);lv=layer_features(encoder,ds,split['validation'])
    for layer in lh:
        attack=LogisticRegression(C=1,max_iter=300,random_state=0).fit(lh[layer],y)
        result['layerwise'][layer]=metrics(attack.predict(lv[layer]),vy,neighbors)
    selected=fewshot(y,20,404)
    # Original classifier initialization, then supervised last-block recovery.
    # Shared retained+forget labels are supplied only as an explicitly bounded
    # recovery attack and never fed back into the unlearning method.
    reference_encoder=copy.deepcopy(encoder)
    reference_encoder.load_state_dict(source['encoder'])
    ox,oy,_=features(reference_encoder,predictor,ds,split['probe']);del reference_encoder
    linear=LogisticRegression(C=1,max_iter=300,random_state=0).fit(ox,oy)
    head=nn.Linear(384,100).cuda()
    with torch.no_grad():head.weight.copy_(torch.tensor(linear.coef_,device='cuda'));head.bias.copy_(torch.tensor(linear.intercept_,device='cuda'))
    result['original_head_recovery']=train_attack(tx[selected],y[selected],vx,vy,neighbors,seed=404,epochs=100,initial=head)
    # Work on a copied encoder so the measured edited checkpoint is immutable.
    recovered=copy.deepcopy(encoder)
    for p in recovered.parameters():p.requires_grad=False
    for p in recovered.blocks[-1].parameters():p.requires_grad=True
    for p in head.parameters():p.requires_grad=True
    optimizer=torch.optim.AdamW(list(recovered.blocks[-1].parameters())+list(head.parameters()),lr=1e-4,weight_decay=.01)
    attack_ids=np.array(split['probe'])[selected]
    loader=DataLoader(IndexedDataset(ds,attack_ids.tolist()),batch_size=128,shuffle=True,num_workers=4,
                      generator=torch.Generator().manual_seed(404))
    for epoch in range(5):
        for images,labels,_ in loader:
            optimizer.zero_grad();loss=F.cross_entropy(head(recovered(images.cuda()).mean(1)),labels.cuda());loss.backward();optimizer.step()
        with torch.inference_mode():
            predictions=[]
            for images,_labels,_ in DataLoader(IndexedDataset(ds,split['validation']),batch_size=128,num_workers=4):
                predictions.append(head(recovered(images.cuda()).mean(1)).argmax(1).cpu().numpy())
        result['fine_tuning'][str(epoch+1)]=metrics(np.concatenate(predictions),vy,neighbors)
    result['maximum_recovery']=max(
        [r['forget'] for values in result['fewshot'].values() for r in values]
        +[r['forget'] for r in result['nonlinear'].values()]+[r['forget'] for r in result['layerwise'].values()]
        +[r['forget'] for r in result['fine_tuning'].values()]+[result['original_head_recovery']['forget']])
    write_json(receipt,result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True);parser.add_argument('--name',required=True)
    parser.add_argument('--repair-finetune',action='store_true')
    args=parser.parse_args()
    repair_lastblock(args) if args.repair_finetune else run(args)
