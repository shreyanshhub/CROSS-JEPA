"""Bounded unattended FA/RA campaign; host stdlib, two serialized GPU workers."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import queue
import statistics
import subprocess
import threading
import time
from pathlib import Path

DATASETS=('tinyimagenet','food101','sun397')
METHODS=('recovery-game','retain_ft','gradient_ascent','neggrad_plus','scrub','bad_teacher','salun','scar')
ROOT=Path('results/whole_campaign/main-v2')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def read(path):return json.loads(Path(path).read_text())


def initial_configs():
    result=[dict(method='recovery-game',tag='lr3e5-logit1',lr=3e-5,logit=1)]
    for rate,tag in [(3e-5,'adamw3e5'),(3e-6,'adamw3e6')]:
        result.extend(dict(method=m,tag=tag,lr=rate,optimizer='adamw',weight_decay=.001) for m in METHODS[1:])
        if rate==3e-5:result.append(dict(method='recovery-game',tag='lr3e5-logit0',lr=3e-5,logit=0))
    return result


def refinement_configs(method):
    if method=='recovery-game':return [dict(method=method,tag='lr3e5-logit10',lr=3e-5,logit=10),dict(method=method,tag='lr3e6-logit1',lr=3e-6,logit=1)]
    if method in ('bad_teacher','scar'):
        rates=[(3e-6,'adam3e6'),(3e-5,'adam3e5')] if method=='bad_teacher' else [(1e-5,'adam1e5'),(1e-4,'adam1e4')]
        return [dict(method=method,tag=tag,lr=rate,optimizer='adam',weight_decay=0.) for rate,tag in rates]
    return [dict(method=method,tag=tag,lr=rate,optimizer='sgd',weight_decay=.0005 if method=='salun' else .001) for rate,tag in [(.01,'sgd1e2'),(.1,'sgd1e1')]]


def name_for(dataset,cfg,seed,steps):return f"{dataset}-whole-{cfg['method']}-{cfg['tag']}-s{seed}-step{steps}-mainv2"


def selection_score(report):
    retained=min(report['worst_deployed_RA_change'],report['worst_fresh_RA_change'])
    tier=0 if retained>=-.01-1e-12 else 1 if retained>=-.03-1e-12 else 2
    if tier==2:return (tier,-retained,report['maximum_deployed_FA'],report['maximum_fresh_FA'])
    return (tier,report['maximum_deployed_FA'],report['maximum_fresh_FA'],-retained)


def family(cfg):return 'whole_recovery' if cfg['method']=='recovery-game' else 'whole_baselines'


def unit_plan(dataset,cfg,seed,steps,gpu,partition='validation',microbatch=2):
    name=name_for(dataset,cfg,seed,steps);where=family(cfg);jobs=[];source=f'results/whole_classification/{dataset}-original/report.json'
    if partition=='validation':
        arguments=['--name',name,'--dataset',dataset,'--seed',str(seed),'--steps',str(steps),'--microbatch',str(microbatch),'--lr',str(cfg['lr'])]
        if cfg['method']=='recovery-game':arguments+=['--hard-attacks','--wide-attacks','--retain-logit-weight',str(cfg['logit'])]
        else:arguments+=['--method',cfg['method'],'--optimizer',cfg['optimizer'],'--weight-decay',str(cfg['weight_decay'])]
        parent=name_for(dataset,cfg,seed,100)
        # SCRUB's total-horizon phase boundary requires independent runs.
        if steps==250 and cfg['method']!='scrub' and Path(f'results/{where}/{parent}/training-resume.pth.tar').exists():
            arguments+=['--resume-from',f'results/{where}/{parent}/training-resume.pth.tar']
        job=dict(name=name,module='cpt_jepa.'+where,arguments=arguments,receipt=f'results/{where}/{name}/report.json',require_receipts=[source],allow_failure=True)
        if cfg['method']=='scar':
            root=read('artifacts/data/external-splits-v1.json')['source_roots']['imagenet_r'];job['mounts']=[f'{root}:{root}:ro']
        jobs.append(job)
    evaluated=name if partition=='validation' else name+'-holdout'
    jobs.append(dict(name=evaluated+'-classification',module='cpt_jepa.whole_classification',arguments=['--name',evaluated,'--dataset',dataset,'--checkpoint',f'results/{where}/{name}/whole-jepa.pth.tar','--method',cfg['method'],'--seed',str(seed),'--partition',partition],
        receipt=f'results/whole_classification/{evaluated}/report.json',require_receipts=[f'results/{where}/{name}/report.json'],allow_failure=True))
    return dict(name=f'campaign-{evaluated}-gpu{gpu}-mb{microbatch}',gpu=gpu,jobs=jobs)


class Campaign:
    def __init__(self):
        ROOT.mkdir(parents=True,exist_ok=True);self.lock=threading.Lock();self.report_lock=threading.Lock();self.catalog=read(ROOT/'catalog.json') if (ROOT/'catalog.json').exists() else {};self.running={}

    def status(self,phase):
        with self.lock:write(ROOT/'state.json',dict(phase=phase,running=self.running,completed=sum(v['status']=='complete' for v in self.catalog.values()),failed=sum(v['status']!='complete' for v in self.catalog.values()),updated_unix=time.time()))

    def execute(self,task,gpu):
        dataset,cfg,seed,steps,partition=task;name=name_for(dataset,cfg,seed,steps);evaluated=name if partition=='validation' else name+'-holdout'
        path=Path('results/whole_classification')/evaluated/'report.json';key=evaluated
        if path.exists():result=read(path)
        else:
            for microbatch in (2,1):
                plan=unit_plan(dataset,cfg,seed,steps,gpu,partition,microbatch);file=Path('artifacts/plans')/(plan['name']+'.json')
                if file.exists() and read(file)!=plan:raise RuntimeError('An unattended plan changed after creation')
                if not file.exists():write(file,plan)
                subprocess.run(['python3','-m','cpt_jepa.study_queue','--plan',str(file)],check=False)
                if path.exists():break
                logs=[Path('artifacts/logs')/f"queue-{plan['name']}-{j['name']}.log" for j in plan['jobs']]
                failure='\n'.join(p.read_text(errors='replace')[-12000:] for p in logs if p.exists())
                if 'out of memory' not in failure.lower():break
                # One engineering retry only, using the same objective/data and
                # a smaller exact-cache microbatch. Preserve all attempt logs.
            result=read(path) if path.exists() else None
        entry=dict(dataset=dataset,config=cfg,seed=seed,steps=steps,partition=partition,name=evaluated,report=str(path),status='complete' if result else 'failed_or_missing')
        if result:entry.update(maximum_deployed_FA=result['maximum_deployed_FA'],maximum_fresh_FA=result['maximum_fresh_FA'],worst_deployed_RA_change=result['worst_deployed_RA_change'],worst_fresh_RA_change=result['worst_fresh_RA_change'])
        with self.lock:self.catalog[key]=entry;write(ROOT/'catalog.json',self.catalog)
        self.report()

    def group(self,tasks,phase):
        if (ROOT/'STOP_AFTER_CURRENT').exists():raise RuntimeError('Stopped by on-disk user control')
        pending=queue.Queue()
        for task in tasks:pending.put(task)
        def worker(gpu):
            while True:
                if (ROOT/'STOP_AFTER_CURRENT').exists():return
                try:task=pending.get_nowait()
                except queue.Empty:return
                with self.lock:self.running[str(gpu)]=name_for(task[0],task[1],task[2],task[3])
                self.status(phase)
                try:self.execute(task,gpu)
                except Exception as error:
                    key=name_for(task[0],task[1],task[2],task[3])+'-'+task[4]
                    with self.lock:self.catalog[key]=dict(status='controller_error',error=repr(error),dataset=task[0],config=task[1],seed=task[2],steps=task[3],partition=task[4]);write(ROOT/'catalog.json',self.catalog)
                finally:
                    with self.lock:self.running.pop(str(gpu),None)
                    pending.task_done()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(worker,(0,1)))
        self.status(phase+'-finished');self.report()

    def best(self,dataset,method):
        candidates=[v for v in self.catalog.values() if v.get('dataset')==dataset and v.get('config',{}).get('method')==method and v.get('seed')==0 and v.get('partition')=='validation' and v['status']=='complete']
        if not candidates:return None
        return min(candidates,key=lambda e:(selection_score(e),e['steps']))

    def retire_state(self,entry):
        # Only successful NEW whole-JEPA scratch optimizer states are retired.
        # Immutable model weights, task heads, results, failures and all CPT
        # artifacts are preserved. Completed jobs never need automatic resume.
        name=name_for(entry['dataset'],entry['config'],entry['seed'],entry['steps']);folder=Path('results')/family(entry['config'])/name
        training=folder/'training-resume.pth.tar'
        if not training.exists() or not (folder/'report.json').exists():return
        if not (Path('results/whole_classification')/name/'report.json').exists():return
        weights=folder/'whole-jepa.pth.tar';report=read(folder/'report.json')
        if not weights.exists() or str(weights)!=report['checkpoint']:raise RuntimeError('Cannot retire scratch state without immutable weights')
        write(folder/'retired-training-state.json',dict(path=str(training),bytes=training.stat().st_size,reason='Finished bounded experiment; immutable three-component weights and complete provenance retained',retired_unix=time.time()))
        training.unlink()

    def report(self):
        with self.report_lock:self._report()

    def _report(self):
        import csv
        out=Path('artifacts/reports/whole-jepa');out.mkdir(parents=True,exist_ok=True);rows=[]
        with self.lock:catalog=list(self.catalog.values())
        for item in catalog:
            if item['status']!='complete':continue
            r=read(item['report'])
            for branch,metrics in r['readouts'].items():
                row=dict(experiment_id='whole-classification-'+r['name'],dataset=r['dataset'],method=r['method'],config=item['config']['tag'],steps=item['steps'],seed=r['seed'],partition=r['partition'],branch=branch,checkpoint_sha256=r['checkpoint_sha256'],receipt=item['report'])
                for mode in ('before','deployed_after','fixed_after','fresh_after'):
                    for endpoint in ('forget','retain','neighbor','retain_macro'):row[mode+'_'+endpoint]=metrics[mode][endpoint]
                rows.append(row)
        if rows:
            with (out/'classification.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        write(out/'coverage.json',dict(completed=len([v for v in catalog if v['status']=='complete']),failed=[v for v in catalog if v['status']!='complete'],methods=list(METHODS),datasets=list(DATASETS),source='All numbers link to immutable experiment receipts; no missing method/seed is treated as zero accuracy.'))
        if (ROOT/'frozen-selection.json').exists():
            summary=[]
            for selected in read(ROOT/'frozen-selection.json'):
                for partition in ('validation','holdout'):
                    found=[]
                    for seed in (0,1,2):
                        name=name_for(selected['dataset'],selected['config'],seed,selected['steps'])+('-holdout' if partition=='holdout' else '')
                        path=Path('results/whole_classification')/name/'report.json'
                        if path.exists():found.append(read(path))
                    for branch in ('context','target','predictor'):
                        for mode in ('deployed_after','fixed_after','fresh_after'):
                            row=dict(dataset=selected['dataset'],method=selected['config']['method'],config=selected['config']['tag'],steps=selected['steps'],partition=partition,branch=branch,readout=mode,seeds_present=len(found),expected_seeds=3)
                            for endpoint in ('forget','retain','neighbor'):
                                values=[r['readouts'][branch][mode][endpoint] for r in found]
                                row[endpoint+'_mean']=statistics.mean(values) if len(values)==3 else ''
                                row[endpoint+'_std']=statistics.stdev(values) if len(values)==3 else ''
                            summary.append(row)
            if summary:
                with (out/'selected-three-seed-summary.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
            write(out/'claim-boundary.json',dict(statistical_superiority_claim=False,publication_readiness_claim=False,novelty_verified=False,
                all_selected_holdout_seeds_present=all(r['seeds_present']==3 for r in summary if r['partition']=='holdout'),
                caveat='Mean/std refer to unlearning randomness from one fixed pretrained source. Paired per-image confidence intervals and raw predictions are in each receipt. Classification accuracy alone does not certify deletion or recovery resistance.'))

    def run(self):
        preflight=read('artifacts/preflight/whole-main-v2.json')
        if not preflight['passed']:raise RuntimeError('Consolidated preflight has not passed')
        configs=initial_configs()
        for steps in (100,250):
            self.group([(d,c,0,steps,'validation') for d in DATASETS for c in configs],f'initial-{steps}')
            if steps==250:
                for d in DATASETS:
                    for c in configs:
                        for horizon in (100,250):self.retire_state(dict(dataset=d,config=c,seed=0,steps=horizon))
        refinement_file=ROOT/'frozen-refinement-plan.json'
        if refinement_file.exists():refinements=read(refinement_file)
        else:
            refinements=[]
            for d in DATASETS:
                for m in METHODS:
                    chosen=self.best(d,m);steps=chosen['steps'] if chosen else 100
                    refinements.extend((d,c,0,steps,'validation') for c in refinement_configs(m))
            write(refinement_file,refinements)
        self.group(refinements,'author-style-refinement')
        selected=[]
        for d in DATASETS:
            for m in METHODS:
                best=self.best(d,m)
                if best:selected.append(best)
        selection=ROOT/'frozen-selection.json'
        if selection.exists():
            frozen=read(selection)
            if frozen!=selected:raise RuntimeError('Frozen operating-point selection changed')
        else:write(selection,selected)
        for item in self.catalog.values():
            if item['status']=='complete' and item.get('partition')=='validation':self.retire_state(item)
        self.group([(e['dataset'],e['config'],seed,e['steps'],'validation') for e in selected for seed in (1,2)],'headline-seeds')
        # Source holdout readouts use the original probe heads; holdout never
        # selects parameters. Each complete source receipt is reused on resume.
        for gpu,d in enumerate(DATASETS):
            name=d+'-original-holdout';receipt=f'results/whole_classification/{name}/report.json'
            plan=dict(name='campaign-source-holdout-'+d,gpu=gpu%2,jobs=[dict(name=name,module='cpt_jepa.whole_classification',arguments=['--name',name,'--dataset',d,'--partition','holdout'],receipt=receipt)])
            path=Path('artifacts/plans')/(plan['name']+'.json');write(path,plan);subprocess.run(['python3','-m','cpt_jepa.study_queue','--plan',str(path)],check=False)
        self.group([(e['dataset'],e['config'],seed,e['steps'],'holdout') for e in selected for seed in (0,1,2)],'frozen-holdout')
        for item in self.catalog.values():
            if item['status']=='complete' and item.get('partition')=='validation':self.retire_state(item)
        self.report();write(ROOT/'finished.json',dict(status='main_comparison_finished_check_coverage',additional_experiments_started=False,selection=str(selection),report='artifacts/reports/whole-jepa/classification.csv',finished_unix=time.time()))
        self.status('finished')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);campaign=Campaign()
        try:campaign.run()
        except Exception as error:write(ROOT/'controller-error.json',dict(error=repr(error),time_unix=time.time()));raise


if __name__=='__main__':main()
