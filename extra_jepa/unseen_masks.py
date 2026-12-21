"""Fresh classifier recovery with held-out I-JEPA masks for every component."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from cpt_jepa.benchmark_runtime import load_benchmark
from cpt_jepa.classification_audit import accuracy
from cpt_jepa.decouple_study import write_json
from cpt_jepa.foundation_profiles import MaskBank
from cpt_jepa.probe_runtime import fitted_readouts
from cpt_jepa.whole_classification import embeddings
from cpt_jepa.whole_jepa import load_system,prepare_inference_storage

class HeldoutBank:
    def __init__(self):self.bank=MaskBank(families=(8,9))
    def get(self,family,batch,device,offset=0):return self.bank.get({0:8,1:9}[family],batch,device,offset)
    def receipt(self):return dict(alias={'0':8,'1':9},underlying=self.bank.receipt())

def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);report=out/'report.json'
    if report.exists():return
    started=time.perf_counter();torch.set_num_threads(8);torch.manual_seed(0)
    ds,_,protocol=load_benchmark(a.dataset);split=protocol['splits'];system,meta=load_system(a.checkpoint)
    for p in system.parameters():p.requires_grad=False
    system.eval();storage=prepare_inference_storage(system);bank=HeldoutBank()
    tx=embeddings(system,ds,split['probe'],out/'cache-probe',meta['checkpoint_sha256'],bank)
    vx=embeddings(system,ds,split['holdout'],out/'cache-holdout',meta['checkpoint_sha256'],bank)
    del system;torch.cuda.empty_cache();y=np.array(ds.targets)[split['probe']];vy=np.array(ds.targets)[split['holdout']]
    fitted,execution=fitted_readouts(tx,y,vx,split['probe'],meta['checkpoint_sha256'],out/'fitted-probes')
    rows={};predictions=dict(ids=split['holdout'],labels=vy)
    for branch,result in zip(['context','target','predictor'],fitted):
        metric=accuracy(result['fresh'],vy,protocol['neighbor_classes']);fa=metric['forget'];ra=metric['retain'];metric['ERB']=2*(1-fa)*ra/(1-fa+ra) if 1-fa+ra else 0
        rows[branch]=dict(fresh=metric,selected_C=result['selected_C'],converged=result['converged']);predictions[branch]=result['fresh']
    np.savez_compressed(out/'predictions.npz',**predictions)
    write_json(report,dict(dataset=a.dataset,method=a.method,seed=a.seed,checkpoint_sha256=meta['checkpoint_sha256'],partition='holdout',mask_families=[8,9],readouts=rows,probe_execution=execution,inference_storage=storage,runtime_seconds=time.perf_counter()-started,scope='Unseen mask families 8 and 9. C chosen only using probe-partition splits; holdout is evaluation only.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--method',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);run(p.parse_args())
