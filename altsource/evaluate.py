"""Fit and evaluate source-specific and fresh probes for the alternative source."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from cpt_jepa.benchmark_runtime import load_benchmark
from cpt_jepa.classification_audit import accuracy
from cpt_jepa.foundation_profiles import MaskBank
from cpt_jepa.probe_runtime import fitted_readouts
from cpt_jepa.upstream import sha256_file
from cpt_jepa.whole_classification import embeddings
from cpt_jepa.whole_jepa import load_system,prepare_inference_storage

def run(a):
 root=Path(a.output);out=root/a.partition;out.mkdir(parents=True,exist_ok=True);report=out/'report.json'
 if report.exists():return
 start=time.perf_counter();torch.set_num_threads(8);torch.manual_seed(0);ds,_,protocol=load_benchmark(a.dataset);split=protocol['splits'];system,meta=load_system(a.checkpoint)
 for p in system.parameters():p.requires_grad=False
 system.eval();storage=prepare_inference_storage(system);bank=MaskBank(families=(0,1))
 tx=embeddings(system,ds,split['probe'],root/'cache-probe',meta['checkpoint_sha256'],bank);vx=embeddings(system,ds,split[a.partition],out/('cache-'+a.partition),meta['checkpoint_sha256'],bank)
 del system;torch.cuda.empty_cache();y=np.asarray(ds.targets)[split['probe']];vy=np.asarray(ds.targets)[split[a.partition]];fitted,execution=fitted_readouts(tx,y,vx,split['probe'],meta['checkpoint_sha256'],root/'fitted-probes')
 source=Path(a.source_dir);source_digest=sha256_file(a.source_checkpoint)
 if a.is_source:
  if meta['checkpoint_sha256']!=source_digest:raise RuntimeError('Source checkpoint mismatch')
  weights=np.stack([x['weight'] for x in fitted]);bias=np.stack([x['bias'] for x in fitted])
  if a.partition=='validation':
   tmp=root/'heads.tmp';
   with tmp.open('wb') as f:np.savez_compressed(f,weight=weights,bias=bias,checkpoint_sha256=source_digest)
   tmp.replace(root/'heads.npz')
 else:
  h=np.load(source/'heads.npz');
  if h['checkpoint_sha256'].item()!=source_digest:raise RuntimeError('Wrong source heads')
  weights=h['weight'];bias=h['bias'];before=np.load(source/a.partition/'predictions.npz');
  if before['ids'].tolist()!=split[a.partition]:raise RuntimeError('Source prediction IDs changed')
 rows={};predictions=dict(ids=split[a.partition],labels=vy)
 for i,(branch,result) in enumerate(zip(('context','target','predictor'),fitted)):
  fresh=result['fresh'];fixed=(vx[:,i]@weights[i].T+bias[i]).argmax(1);before_pred=fresh if a.is_source else before[branch+'_fresh_after'];rows[branch]={}
  for key,guess in [('before',before_pred),('fixed_after',fixed),('fresh_after',fresh)]:
   metric=accuracy(guess,vy,protocol['neighbor_classes']);fa,ra=metric['forget'],metric['retain'];metric['ERB']=2*(1-fa)*ra/(1-fa+ra) if 1-fa+ra else 0;rows[branch][key]=metric;predictions[branch+'_'+key]=guess
  rows[branch]['selected_C']=result['selected_C'];rows[branch]['converged']=result['converged']
 np.savez_compressed(out/'predictions.npz',**predictions)
 if sha256_file(meta['checkpoint'])!=meta['checkpoint_sha256']:raise RuntimeError('Checkpoint changed during evaluation')
 value=dict(dataset=a.dataset,seed=a.seed,method=a.method,partition=a.partition,source_checkpoint_sha256=source_digest,checkpoint_sha256=meta['checkpoint_sha256'],readouts=rows,probe_execution=execution,inference_storage=storage,runtime_seconds=time.perf_counter()-start,scope='Alternative ImageNet-22K-pretrained I-JEPA source; C selected only on probe images; transfer evaluation on frozen benchmark splits. This is not an independent random seed of ImageNet-1K pretraining.')
 tmp=report.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--method',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--partition',choices=['validation','holdout'],required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--source-checkpoint',required=True);p.add_argument('--source-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--is-source',action='store_true');run(p.parse_args())
