"""Balanced few-label supervised recovery that updates all JEPA components."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,roc_curve
from cpt_jepa.benchmark_runtime import load_benchmark,augmented_batch,clean_batch
from cpt_jepa.foundation_profiles import BatchMaskBank,MaskBank
from cpt_jepa.gradient_cache import cached_profile_backward
from cpt_jepa.upstream import sha256_file
from cpt_jepa.whole_jepa import load_system,system_profiles,released_state

BRANCHES=('context','target','predictor','joint')
def scores(values,heads):
 return [heads[i](values[:,i]).flatten() for i in range(3)]+[heads[3](values.flatten(1)).flatten()]
def partition_ids(protocol,targets,seed,shots):
 y=np.asarray(targets);probe=np.asarray(protocol['splits']['probe']);hold=np.asarray(protocol['splits']['holdout']);rng=np.random.default_rng(194+seed)
 pos=probe[y[probe]==0];neg=probe[y[probe]!=0];count=min(shots,len(pos),len(neg))
 if count<10:raise RuntimeError('Insufficient probe examples for recovery attack')
 p=rng.choice(pos,count,replace=False);n=rng.choice(neg,count,replace=False);hrng=np.random.default_rng(20261219);hp=hold[y[hold]==0];hn=hold[y[hold]!=0];hp=hrng.choice(hp,min(250,len(hp)),replace=False);hn=hrng.choice(hn,min(1000,len(hn)),replace=False)
 if set(np.concatenate([p,n])) & set(np.concatenate([hp,hn])):raise RuntimeError('Attack training overlaps heldout')
 return p,n,np.concatenate([hp,hn])

def run(a):
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);report=out/'report.json'
 if report.exists():return
 started_all=time.perf_counter();torch.set_num_threads(8);torch.manual_seed(10000+a.attack_seed);rng=np.random.default_rng(2400+a.attack_seed)
 ds,raw,protocol=load_benchmark(a.dataset);system,meta=load_system(a.checkpoint);system.eval();original_digest=meta['checkpoint_sha256'];pos,neg,hold=partition_ids(protocol,ds.targets,a.attack_seed,a.shots)
 heads=torch.nn.ModuleList([torch.nn.Linear(1280,1) for _ in range(3)]+[torch.nn.Linear(3840,1)]).cuda();params=[p for p in system.parameters() if p.requires_grad];optimizer=torch.optim.AdamW([dict(params=params,lr=a.lr),dict(params=list(heads.parameters()),lr=a.head_lr)],weight_decay=.001,foreach=False)
 path=out/'attack-resume.pth.tar';step0=0;curve={};elapsed=0.
 if path.exists():
  v=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
  if v['config']!=vars(a) or v['input_digest']!=original_digest:raise RuntimeError('Attack resume mismatch')
  for name in ('encoder','predictor','target_encoder'):getattr(system,name).load_state_dict(v[name],strict=True)
  heads.load_state_dict(v['heads']);optimizer.load_state_dict(v['optimizer']);step0=v['step'];curve=v['curve'];rng.bit_generator.state=v['rng'];torch.set_rng_state(v['torch_rng']);torch.cuda.set_rng_state_all(v['cuda_rng']);elapsed=v['elapsed'];del v
 bank=MaskBank(families=(0,1));labels=(np.asarray(ds.targets)[hold]==0).astype(int)
 @torch.no_grad()
 def measure(step):
  predictions=[]
  for off in range(0,len(hold),a.eval_batch):
   x=clean_batch(ds,hold[off:off+a.eval_batch])
   with torch.autocast('cuda',dtype=torch.bfloat16):v=system_profiles(system,x,(0,1),bank,depths=False).float()
   predictions.append(torch.stack(scores(v,heads),1).float().cpu().numpy())
  p=np.concatenate(predictions);result={}
  for i,branch in enumerate(BRANCHES):
   fpr,tpr,_=roc_curve(labels,p[:,i]);result[branch]=dict(auroc=float(roc_auc_score(labels,p[:,i])),balanced_accuracy=float(balanced_accuracy_score(labels,p[:,i]>=0)),tpr_at_fpr05=float(tpr[fpr<=.05].max()),tpr_at_fpr10=float(tpr[fpr<=.1].max()))
  np.savez_compressed(out/f'predictions-{step:04d}.npz',ids=hold,labels=labels,scores=p);return result
 if not curve:curve['0']=measure(0)
 torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 for step in range(step0,a.steps):
  ids=np.concatenate([rng.choice(pos,a.batch//2,replace=True),rng.choice(neg,a.batch//2,replace=True)]);images=augmented_batch(raw,ids,rng,brightness=False);y=torch.tensor(np.asarray(ds.targets)[ids]==0,device='cuda',dtype=torch.float32)
  bank_train=BatchMaskBank(len(ids),rng.integers(100000,100000000,size=2),npred=4);optimizer.zero_grad(set_to_none=True)
  def objective(v):return torch.stack([F.binary_cross_entropy_with_logits(z,y) for z in scores(v,heads)]).mean(),{}
  loss,_=cached_profile_backward(lambda x,offset:system_profiles(system,x,(0,1),bank_train,offset=offset,depths=False),images,objective,a.microbatch,context_factory=lambda:torch.autocast('cuda',dtype=torch.bfloat16),objective_parameters=heads.parameters(),with_offsets=True)
  torch.nn.utils.clip_grad_norm_(params+list(heads.parameters()),1.,error_if_nonfinite=True);optimizer.step()
  if (step+1)%25==0 or step+1==a.steps:
   curve[str(step+1)]=measure(step+1);print(json.dumps(dict(step=step+1,loss=float(loss),curve=curve[str(step+1)])),flush=True)
   temp=path.with_suffix('.tmp');torch.save(dict(**released_state(system),heads=heads.state_dict(),optimizer=optimizer.state_dict(),step=step+1,curve=curve,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),elapsed=elapsed+time.perf_counter()-start,config=vars(a),input_digest=original_digest),temp);temp.replace(path)
 result_checkpoint=out/'attacked-whole-jepa.pth.tar';temp=result_checkpoint.with_suffix('.tmp');torch.save(dict(**released_state(system),heads=heads.state_dict(),attack_input_sha256=original_digest),temp);temp.replace(result_checkpoint)
 if sha256_file(meta['checkpoint'])!=original_digest:raise RuntimeError('Attack input checkpoint changed')
 result=dict(dataset=a.dataset,method=a.method,seed=a.seed,attack_seed=a.attack_seed,initial_checkpoint_sha256=original_digest,attacked_checkpoint_sha256=sha256_file(result_checkpoint),shots_per_class=len(pos),positive_probe_ids=pos.tolist(),negative_probe_ids=neg.tolist(),holdout_ids=hold.tolist(),updates=a.steps,curve=curve,parameter_scope='context encoder, predictor, target encoder, four binary heads',optimization_wall_seconds=elapsed+time.perf_counter()-start,end_to_end_seconds=time.perf_counter()-started_all,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,scope='Balanced supervised weight-recovery attack on probe labels, tested on frozen stratified holdout subset. This measures target-class recoverability, not membership inference. Compare against source and budgeted from-scratch controls to distinguish learning from previously retained information.')
 temporary=report.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(report)
 # Only this completed attack\'s own resumable optimizer state is retired; the attacked model and results remain.
 if path.exists():path.unlink()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--method',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--attack-seed',type=int,required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--shots',type=int,default=50);p.add_argument('--steps',type=int,default=100);p.add_argument('--batch',type=int,default=64);p.add_argument('--microbatch',type=int,default=2);p.add_argument('--eval-batch',type=int,default=8);p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--head-lr',type=float,default=1e-3);run(p.parse_args())
