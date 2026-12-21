"""Training and evaluation tasks for CROSS-JEPA."""
import os,json,statistics,sys,subprocess,time,shutil,fcntl,traceback
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
from threading import local,Lock
D=['sun397','tinyimagenet','food101']
W=P('results/whole_classification')
R=P('results/v2')
A=P('results/studies')
Q=P('queue')
T=local()
lock=Lock()
def read(p):return json.loads(P(p).read_text())
def save(p,x):
 p=P(p);p.parent.mkdir(exist_ok=True,parents=True)
 t=p.with_suffix('.new');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def log(**kw):
 with lock:
  with open('queue/events.jsonl','a') as f:print(json.dumps(dict(time=time.time(),gpu=getattr(T,'gpu',None),**kw)),file=f)
def clean(folder,weights=False):
 folder=P(folder)
 assert folder.resolve().is_relative_to(P('results').resolve()) and 'original' not in str(folder)
 for item in folder.glob('cache-*'):
  if item.is_dir() and not item.is_symlink():shutil.rmtree(item)
 if weights:
  for file in ['whole-jepa.pth.tar','attacked-whole-jepa.pth.tar','training-resume.pth.tar']:
   (folder/file).unlink(missing_ok=True)
def job(tag,module,out,args,space=30):
 out=P(out)
 if (out/'report.json').exists():return read(out/'report.json')
 cmd=['bash','gpu.sh',str(T.gpu),module]+list(map(str,args))
 while True:
  if (Q/'PAUSE').exists():time.sleep(30);continue
  free=shutil.disk_usage('.').free/2**30
  mem=int(subprocess.check_output(['nvidia-smi','-i',str(T.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits']))
  if free>=space and mem>= ((32768 if tag=='sun397-search0-s0' else 33300) if module in ['cpt_jepa.score_v2','weightattack.evaluate'] else 11000):break
  save(Q/f'gpu{T.gpu}.json',dict(waiting=tag,free_gib=free,free_mib=mem));time.sleep(60)
 for attempt in range(2):
  start=time.time();save(Q/f'gpu{T.gpu}.json',dict(job=tag,start=start,command=cmd))
  log(start=tag,command=cmd)
  with open('queue/'+tag+'.log','a') as f:code=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
  wall=time.time()-start;log(end=tag,code=code,seconds=wall)
  if not code and (out/'report.json').exists():
   save(out/'execution.json',dict(command=cmd,elapsed=wall,gpu=T.gpu,start=start));return read(out/'report.json')
  if module=='cpt_jepa.score_v2' and (out/'loss.jsonl').exists() and not (out/'training-resume.pth.tar').exists():
   (out/'loss.jsonl').rename(out/f'failed-{int(start)}.jsonl')
  time.sleep(15)
 raise RuntimeError(tag+' failed, see logs')
def train(n,d,s,h,folder=None,prev='original',forget='0',exclude='0',alt=False):
 out=folder or R/n
 count=10 if len(forget.split(','))==10 else h["count"]
 args=['--name',n,'--output',out,'--dataset',d,'--seed',s,'--lr',h['lr'],'--steps',h['steps'],'--microbatch',2,'--checkpoint-every',0,'--initial-checkpoint',prev,'--forget-classes',forget,'--exclude-classes',exclude,'--support-forget',count,'--query-forget',count,'--rank-weight',h['rank'],'--support-retain',h['retain'],'--query-retain',h['retain'],'--retain-logit-weight',h['kl'],'--ce',h['ce'],'--margin',h['margin'],'--match',h.get('match',1),'--recover',h.get('recover',.5)]
 if alt:args+=['--source-heads',f'/alt/results/source-{d}/heads.npz']
 z=job(n,'cpt_jepa.score_v2',out,args)
 assert z['dataset']==d and z['steps']==h['steps'] and z['seed']==s and z['lr']==h['lr'] and all(v['changed_parameters']>0 for v in z['component_changes'].values())
 return out/'whole-jepa.pth.tar'
def base(d,s):return ['--dataset',d,'--seed',s,'--method','SCORE_JEPA_v2_rank']
def evaluate(n,d,s,part):
 name=n+('-holdout' if part=='holdout' else '')
 result=job(name+'-eval','cpt_jepa.whole_classification',W/name,base(d,s)+['--name',name,'--partition',part,'--checkpoint',R/n/'whole-jepa.pth.tar'])
 assert result['partition']==part and result['checkpoint_sha256']==read(R/n/'report.json')['checkpoint_sha256']
 return result
def selected(d):return read('logs/queue/selection.json')[d]
def name(d,s):return d+'-'+selected(d)['tag']+'-s'+str(s)
def main(d,s):
 n=name(d,s);train(n,d,s,selected(d)['settings'])
 evaluate(n,d,s,'validation');evaluate(n,d,s,'holdout')
 clean(W/n);clean(W/(n+'-holdout'))
def attack(d,s):
 n=name(d,s);p=R/n/'whole-jepa.pth.tar';out=A/'weight'/n
 job(n+'-weight','weightattack.evaluate',out,base(d,s)+['--attack-seed',s,'--steps',100,'--checkpoint',p,'--output',out],space=62)
 clean(out,True)
def masks(d,s):
 n=name(d,s);p=R/n/'whole-jepa.pth.tar';out=A/'unseen'/n;mlp=A/'nonlinear'/n
 job(n+'-unseen','extra_jepa.unseen_masks',out,base(d,s)+['--checkpoint',p,'--output',out])
 job(n+'-mlp','attack_jepa.evaluate',mlp,base(d,s)+['--probe',out/'cache-probe','--holdout',out/'cache-holdout','--receipt',out/'report.json','--output',mlp])
 clean(out)
def ablate(d,s,variant):
 n=f'{d}-{variant}-s{s}'
 h=selected(d)['settings'].copy();h.update({'noRank':dict(rank=0),'noKL':dict(kl=0),'noLOO':dict(recover=0),'noMatch':dict(match=0),'noCE':dict(ce=0)}[variant])
 train(n,d,s,h);evaluate(n,d,s,'validation');evaluate(n,d,s,'holdout')
 clean(W/n);clean(W/(n+'-holdout'));clean(R/n,True)
def alternate(d,s):
 n=f'{d}-alt-s{s}';folder=A/'alternate'/n
 src='/alt/checkpoints/IN22K-vit.h.14-900e.pth.tar'
 p=train(n,d,s,selected(d)['settings'],folder,src,alt=True)
 for part in ('validation','holdout'):
  job(n+'-'+part,'altsource.evaluate',folder/part,base(d,s)+['--checkpoint',p,'--source-checkpoint',src,'--source-dir','/alt/results/source-'+d,'--output',folder,'--partition',part])
  clean(folder/part)
 clean(folder,True)
def seq(s,kind):
 prev='original';d='tinyimagenet'
 for t in (range(1,11) if kind=='sequential' else [10]):
  n=f'{d}-{kind}-s{s}-stage{t}';folder=A/kind/n
  group=','.join(map(str,range(t)))
  h=dict(selected(d)['settings'],steps=100 if kind=='sequential' else 1000)
  p=train(n,d,s,h,folder,prev,str(t-1) if kind=='sequential' else group,group)
  for part in ('validation','holdout'):
   job(n+'-'+part,'multiforget.evaluate',folder/part,base(d,s)+['--stage',t,'--forget-classes',group,'--checkpoint',p,'--partition',part,'--output',folder/part])
   clean(folder/part)
  clean(folder)
  if prev!='original':clean(prev.parent,True)
  prev=p
 clean(folder,True)
def cost(d,steps):
 n=f'{d}-cost{steps}-s0';h=dict(selected(d)['settings'],steps=steps)
 train(n,d,0,h);clean(R/n,True)
def execute(g,task):
 T.gpu=g
 op,*args=task
 globals()[op](*args)
 save(Q/'done'/('-'.join(map(str,task))+'.json'),dict(task=task,finished=time.time()))

def phase(pool,tasks):
 import queue
 pending=queue.Queue()
 for task in tasks:
  if not (Q/'done'/('-'.join(map(str,task))+'.json')).exists():pending.put(task)
 def worker(g):
  while True:
   try:task=pending.get_nowait()
   except queue.Empty:break
   try:execute(g,task)
   except Exception:
    log(failed=task,error=traceback.format_exc());traceback.print_exc()
  save(Q/f'gpu{g}.json',dict(idle=True))
 futures=[pool.submit(worker,g) for g in [0,1]]
 for f in futures:f.result()
 return all((Q/'done'/('-'.join(map(str,t))+'.json')).exists() for t in tasks)
# Search happens exclusively on calibration and validation, with model selection
# locked before holdout. All history survives cleanup of temporary model files.
def targets(d):
 vals=read('logs/frozen/validation.json')[d].values()
 return {k:max(x[k] for x in vals) for k in ('fresh_ERB','deployed_ERB')}
def propose(d,i):
 lr=2.5e-5 if d=='tinyimagenet' else (5e-6 if d=='food101' else 4e-6)
 h=dict(lr=lr,steps=100,rank=1.,ce=.035,margin=.014,kl=.15,match=.12,recover=.04,count=12,retain=24)
 if i==0:return h
 if i==1:return dict(h,ce=.0,margin=.004,kl=.4,match=.025,recover=.01,rank=1.3)
 if i==2:return dict(h,lr=lr*1.25,ce=.19,margin=.02,kl=.05,rank=1.6,steps=140)
 p=winner(d,range(3 if i<6 else 6))
 h=p['settings']
 weak=p['metrics']['fresh_ERB']<targets(d)['fresh_ERB']
 if i==3:return dict(h,rank=h['rank']*1.45,steps=160,lr=h['lr']*.85,match=.01,ce=h['ce']*.6)
 if i==4:return dict(h,steps=140,retain=40,lr=h['lr']*.65,ce=max(.04,h['ce']),kl=.3)
 if i==5:return dict(h,ce=.08 if weak else .28,margin=.01,lr=min(3e-5,h['lr']*1.6),rank=2.,kl=.08,steps=150)
 if i==6:return dict(h,rank=1.5,match=0.,recover=0.,ce=.015,margin=.002,kl=.1,steps=180,count=16,retain=40)
 if i==7:return dict(h,ce=.12 if weak else .32,margin=.015,kl=.05,retain=48,steps=160,rank=2.)
 if i==8:return dict(h,steps=200,lr=h['lr']*.75,rank=h['rank']*1.3,ce=max(.035,h['ce']),margin=.008)
 raise ValueError(i)
def entry(d,i,s):
 return Q/'validation'/f'{d}-{i}-{s}.json'
def trial(d,i,s):
 from compare import metrics
 h=propose(d,i);n=f'{d}-search{i}-s{s}'
 train(n,d,s,h)
 z=evaluate(n,d,s,'validation')
 assert z['partition']=='validation'
 m=metrics(z)
 v=min(z['worst_deployed_RA_change'],z['worst_fresh_RA_change'])*100
 save(entry(d,i,s),dict(index=i,seed=s,dataset=d,metrics=m,worst_ra_change=v,settings=h,wall_seconds=read(R/n/'execution.json')['elapsed']))
 clean(W/n);clean(R/n,True)
def assess(d,i,seeds):
 rows=[read(entry(d,i,s)) for s in seeds]
 avg=lambda key:statistics.mean(x['metrics'][key] for x in rows)
 metrics={k:avg(k) for k in rows[0]['metrics']}
 ra=min(x['worst_ra_change'] for x in rows)
 goals=targets(d)
 a,b=(metrics[k]-goals[k] for k in ('fresh_ERB','deployed_ERB'))
 # Fresh recovery is the primary endpoint. Do not trade away retention or
 # declare success based on a single head, seed, or a collapsed model.
 rank=(ra>=-3 and a>0 and b>0,ra>=-3, min(a,0)+.4*min(b,0)+.15*a+.08*b+min(0,ra+1),-statistics.mean(x['wall_seconds'] for x in rows))
 return dict(index=i,settings=rows[0]['settings'],metrics=metrics,rank=rank,goals=goals,meets=ra>=-3 and a>0 and b>0,minimum_RA_change=ra)
def winner(d,indices,seeds=(0,)):
 return max((assess(d,i,seeds) for i in indices),key=lambda x:x['rank'])
def runphase(pool,title,tasks):
 save(Q/'status.json',dict(phase=title,jobs=tasks))
 if not phase(pool,tasks):raise RuntimeError(title+' incomplete, see events log')
