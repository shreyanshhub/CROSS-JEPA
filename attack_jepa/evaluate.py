"""Disjoint-probe nonlinear binary recovery evaluation on cached model representations."""
import argparse,json,time,warnings
from pathlib import Path
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

def features(folder,ids,digest):
 arrays=[];actual=[]
 for p in sorted(Path(folder).glob('*.npz')):
  z=np.load(p,allow_pickle=False)
  if z['checkpoint_sha256'].item()!=digest:raise RuntimeError('Feature checkpoint mismatch')
  arrays.append(z['features']);actual.extend(z['ids'].tolist())
 if actual!=ids:raise RuntimeError('Feature IDs do not match frozen protocol')
 return np.concatenate(arrays)
def run(a):
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if (out/'report.json').exists():return
 t=time.time();protocol=json.loads((Path('/workspace/results/benchmark_protocol')/a.dataset/'protocol.json').read_text());manifest=json.loads((Path('/workspace')/protocol['manifest']).read_text());labels=np.array([r['label'] for r in manifest['records']]);split=protocol['splits']
 report=json.loads(Path(a.receipt).read_text());digest=report['checkpoint_sha256'];x=features(a.probe,split['probe'],digest);v=features(a.holdout,split['holdout'],digest);y=(labels[split['probe']]==0).astype(int);vy=(labels[split['holdout']]==0).astype(int)
 if min(np.bincount(y))<10 or min(np.bincount(vy))<2:raise ValueError('Insufficient forgotten/retained images')
 fit,sel=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=829);rng=np.random.default_rng(3281)
 def balanced(indices):
  pos=indices[y[indices]==1];neg=indices[y[indices]==0];return np.concatenate([pos,rng.choice(neg,len(pos),replace=False)])
 allresults={};preds=dict(ids=split['holdout'],labels=vy)
 for branch,index in [('context',0),('target',1),('predictor',2),('joint',None)]:
  tx=x.reshape(len(x),-1) if index is None else x[:,index];vx=v.reshape(len(v),-1) if index is None else v[:,index];train=balanced(fit);sc=StandardScaler().fit(tx[train]);xf=sc.transform(tx[train]);xs=sc.transform(tx[sel]);candidates=[]
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',ConvergenceWarning)
   for alpha in (.001,.1):
    model=MLPClassifier(hidden_layer_sizes=(64,),alpha=alpha,max_iter=150,random_state=829,early_stopping=True,n_iter_no_change=10)
    model.fit(xf,y[train]);score=roc_auc_score(y[sel],model.predict_proba(xs)[:,1]);candidates.append((float(score),alpha))
   best=max(candidates,key=lambda v:v[0]);train=balanced(np.arange(len(y)));sc=StandardScaler().fit(tx[train]);model=MLPClassifier(hidden_layer_sizes=(64,),alpha=best[1],max_iter=150,random_state=829,early_stopping=True,n_iter_no_change=10);model.fit(sc.transform(tx[train]),y[train]);scores=model.predict_proba(sc.transform(vx))[:,1]
  allresults[branch]=dict(auroc=float(roc_auc_score(vy,scores)),balanced_accuracy=float(balanced_accuracy_score(vy,scores>=.5)),selection_auroc=best[0],alpha=best[1],selection_candidates=candidates,training_class_counts=[int((y[train]==0).sum()),int((y[train]==1).sum())],iterations=int(model.n_iter_));preds[branch+'_score']=scores
 np.savez_compressed(out/'scores.npz',**preds)
 receipt=dict(dataset=a.dataset,method=a.method,seed=a.seed,checkpoint_sha256=digest,attacks=allresults,runtime_seconds=time.time()-t,scope='Binary forgotten-vs-retained nonlinear probe, balanced probe training, probe-only hyperparameter selection, holdout evaluation; AUROC is class information recovery, not membership inference or multiclass accuracy.')
 tmp=out/'report.tmp';tmp.write_text(json.dumps(receipt,indent=2)+'\n');tmp.replace(out/'report.json')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--method',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--probe',required=True);p.add_argument('--holdout',required=True);p.add_argument('--receipt',required=True);p.add_argument('--output',required=True);run(p.parse_args())
