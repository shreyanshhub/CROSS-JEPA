"""Stronger standardized probes with attacker-side-only model selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier,NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .controlled_eval import evaluation_datasets
from .controlled_train import TrainConfig,build_models
from .decouple_study import PATHS,ROOT,write_json
from .mask_revoke import features,metrics
from .recovery_audit import layer_features,train_attack,binary_attack
from .upstream import sha256_file,git_commit


def selected_linear(tx,y,vx,vy,neighbors):
    fit,selection=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=829)
    scaler=StandardScaler().fit(tx[fit]);xf=scaler.transform(tx[fit]);xs=scaler.transform(tx[selection])
    scores=[]
    for c in (.1,1.,10.):
        model=LogisticRegression(C=c,max_iter=2000,random_state=0).fit(xf,y[fit])
        scores.append(float((model.predict(xs)==y[selection]).mean()))
    best=(.1,1.,10.)[int(np.argmax(scores))]
    scaler=StandardScaler().fit(tx)
    model=LogisticRegression(C=best,max_iter=3000,random_state=0).fit(scaler.transform(tx),y)
    result=metrics(model.predict(scaler.transform(vx)),vy,neighbors)
    result.update(selected_C=best,selection_scores=scores,converged=bool(model.n_iter_.max()<3000))
    return result,scaler.transform(tx),scaler.transform(vx)


def selected_svm(tx,y,vx,vy,return_scores=False):
    chosen=np.concatenate([np.flatnonzero(y==0),np.flatnonzero(y!=0)[::5]])
    tx=tx[chosen];binary=y[chosen]==0
    fit,selection=train_test_split(np.arange(len(binary)),test_size=.2,stratify=binary,random_state=829)
    scaler=StandardScaler().fit(tx[fit]);xf=scaler.transform(tx[fit]);xs=scaler.transform(tx[selection])
    candidates=[]
    for c in (.1,1.,10.):
        for gamma in (.5/tx.shape[1],1./tx.shape[1],2./tx.shape[1]):
            model=SVC(C=c,gamma=gamma,class_weight='balanced').fit(xf,binary[fit])
            score=roc_auc_score(binary[selection],model.decision_function(xs))
            candidates.append((float(score),c,gamma))
    best=max(candidates,key=lambda item:item[0]);scaler=StandardScaler().fit(tx)
    model=SVC(C=best[1],gamma=best[2],class_weight='balanced').fit(scaler.transform(tx),binary)
    scores=model.decision_function(scaler.transform(vx))
    result=dict(auroc=float(roc_auc_score(vy==0,scores)),
                selected_C=best[1],selected_gamma=best[2],attacker_selection_auroc=best[0],candidates=candidates)
    return (result,scores) if return_scores else result


def run(args):
    out=Path('results/strong_recovery_audit')/args.name
    if (out/'report.json').exists():print((out/'report.json').read_text());return
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8);torch.manual_seed(0)
    source=torch.load(PATHS['original'],map_location='cpu',weights_only=False)
    actual=PATHS.get(args.checkpoint,args.checkpoint);state=torch.load(actual,map_location='cpu',weights_only=False)
    encoder,predictor,target=build_models(TrainConfig(**source['config']),torch.device('cuda'));del target
    encoder.load_state_dict(state['encoder']);predictor.load_state_dict(state.get('predictor',source['predictor']))
    encoder.eval();predictor.eval();protocol=json.loads((ROOT/'protocol.json').read_text());split=protocol['splits'];neighbors=protocol['neighbor_classes']
    ds,_=evaluation_datasets('data/raw')
    tx,y,mx=features(encoder,predictor,ds,split['probe'],families=(8,9))
    vx,vy,mv=features(encoder,predictor,ds,split['validation'],families=(8,9))
    full,scaled_tx,scaled_vx=selected_linear(tx,y,vx,vy,neighbors)
    result=dict(name=args.name,source_commit=git_commit(),checkpoint=actual,checkpoint_sha256=sha256_file(actual),
                attacker_selection='20% of probe-fitting images only; no unlearning/held-out validation data selects attack hyperparameters',
                mask_families=[8,9],full_linear=full,rbf_svm=selected_svm(tx,y,vx,vy),nonlinear={},binary={},layerwise={})
    for name,attack in [('knn_scaled',KNeighborsClassifier(n_neighbors=5,metric='cosine')),('centroid_scaled',NearestCentroid())]:
        attack.fit(scaled_tx,y);result[name]=metrics(attack.predict(scaled_vx),vy,neighbors)
    for seed in (451,829,1021):
        result['nonlinear'][str(seed)]=train_attack(scaled_tx,y,scaled_vx,vy,neighbors,seed,epochs=200)
        result['binary'][str(seed)]=dict(full_mlp_auroc=binary_attack(tx,y,vx,vy,seed),joint_mlp_auroc=binary_attack(mx,y,mv,vy,seed))
    lt=layer_features(encoder,ds,split['probe']);lv=layer_features(encoder,ds,split['validation'])
    for layer in lt:
        result['layerwise'][layer]=selected_linear(lt[layer],y,lv[layer],vy,neighbors)[0]
    result['maximum_recovery']=max([result['full_linear']['forget'],result['knn_scaled']['forget'],result['centroid_scaled']['forget']]
        +[r['forget'] for r in result['nonlinear'].values()]+[r['forget'] for r in result['layerwise'].values()])
    write_json(out/'report.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True);parser.add_argument('--name',required=True)
    run(parser.parse_args())
