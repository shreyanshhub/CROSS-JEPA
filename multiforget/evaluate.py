"""Evaluate all previously forgotten classes after every sequential stage."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from cpt_jepa.benchmark_runtime import load_benchmark
from cpt_jepa.foundation_profiles import MaskBank
from cpt_jepa.foundation_runtime import PRISTINE_HASH
from cpt_jepa.probe_runtime import fitted_readouts
from cpt_jepa.upstream import sha256_file
from cpt_jepa.whole_classification import embeddings
from cpt_jepa.whole_jepa import load_system,prepare_inference_storage

def metrics(pred,labels,classes):
 mask=np.isin(labels,classes);retain=~mask
 if not mask.any() or not retain.any():raise ValueError('Missing forgotten or retained evaluation examples')
 fa=float((pred[mask]==labels[mask]).mean());ra=float((pred[retain]==labels[retain]).mean());erb=2*(1-fa)*ra/(1-fa+ra) if 1-fa+ra else 0.
 return dict(FA=fa,RA=ra,ERB=erb,per_forget_class={str(c):float((pred[labels==c]==c).mean()) for c in classes},counts={str(c):int((labels==c).sum()) for c in classes},retain_count=int(retain.sum()))

def run(a):
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);path=out/'report.json'
 if path.exists():return
 started=time.perf_counter();torch.set_num_threads(8);torch.manual_seed(0)
 classes=[int(x) for x in a.forget_classes.split(',')];ds,_,protocol=load_benchmark(a.dataset);split=protocol['splits'];sys,meta=load_system(a.checkpoint)
 for p in sys.parameters():p.requires_grad=False
 sys.eval();storage=prepare_inference_storage(sys);bank=MaskBank(families=(0,1));cache=out.parent/'cache-probe'
 tx=embeddings(sys,ds,split['probe'],cache,meta['checkpoint_sha256'],bank)
 vx=embeddings(sys,ds,split[a.partition],out/('cache-'+a.partition),meta['checkpoint_sha256'],bank)
 del sys;torch.cuda.empty_cache();y=np.asarray(ds.targets)[split['probe']];vy=np.asarray(ds.targets)[split[a.partition]]
 fitted,execution=fitted_readouts(tx,y,vx,split['probe'],meta['checkpoint_sha256'],out.parent/'fitted-probes')
 source=Path('results/whole_classification')/(a.dataset+'-original');head=np.load(source/'heads.npz');assert head['checkpoint_sha256'].item()==PRISTINE_HASH
 before_path=source if a.partition=='validation' else source.with_name(source.name+'-holdout');before=np.load(before_path/'predictions.npz');assert before['ids'].tolist()==split[a.partition]
 rows={};predictions=dict(ids=split[a.partition],labels=vy)
 for i,(branch,result) in enumerate(zip(('context','target','predictor'),fitted)):
  fixed=(vx[:,i]@head['weight'][i].T+head['bias'][i]).argmax(1);fresh=result['fresh'];source_pred=before[branch+'_fresh']
  rows[branch]=dict(before=metrics(source_pred,vy,classes),fixed_after=metrics(fixed,vy,classes),fresh_after=metrics(fresh,vy,classes),selected_C=result['selected_C'],converged=result['converged']);predictions[branch+'_fixed']=fixed;predictions[branch+'_fresh']=fresh;predictions[branch+'_before']=source_pred
 np.savez_compressed(out/'predictions.npz',**predictions)
 if sha256_file(meta['checkpoint'])!=meta['checkpoint_sha256']:raise RuntimeError('Checkpoint changed')
 report=dict(dataset=a.dataset,method=a.method,seed=a.seed,stage=a.stage,forget_classes=classes,partition=a.partition,checkpoint_sha256=meta['checkpoint_sha256'],readouts=rows,probe_execution=execution,inference_storage=storage,runtime_seconds=time.perf_counter()-started,scope='Previously requested classes jointly excluded from retain metrics; per-class FA included. Fresh probes fit only on probe data; holdout untouched by selection.')
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(path)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--method',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--stage',type=int,required=True);p.add_argument('--forget-classes',required=True);p.add_argument('--partition',choices=('validation','holdout'),required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);run(p.parse_args())
