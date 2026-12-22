import subprocess,os,json,sys
from pathlib import Path as P
root=P('review_run')
plan=json.loads(P('review/plan.json').read_text())
def key(d,m,c,s,i,v='full'):return f'{d}-{m}-c{c}-s{s}-i{i}-{v}'
def train(g,d,m,c,s,i,v='full',prefixes=None):
    n=key(d,m,c,s,i,v);h=root/'models'/n
    if (h/'report.json').exists():return
    if h.exists() and (h/'loss.jsonl').exists():raise RuntimeError('Incomplete attempt: '+n)
    lr=plan['lr'][i//3];steps=plan['steps'][i%3]
    args=['--name',n,'--dataset',d,'--steps',steps,'--lr',lr,'--microbatch',int(os.getenv('MICRO','6')),'--checkpoint-every',0,'--seed',s]
    if m=='cross':
        mod='review.cross'
        args+=['--output',h,'--forget-classes',c,'--exclude-classes',c,'--source-heads',root/'source'/d/'heads.npz','--support-forget',12,'--query-forget',12,'--support-retain',48,'--query-retain',48,'--rank-weight',2,'--match',.12,'--recover',.04,'--margin',.015,'--retain-logit-weight',.05,'--ce',.32]
    else:
        mod='review.baselines'
        args+=['--method',m,'--forget-batch',24,'--retain-batch',96,'--optimizer','adamw','--weight-decay',.001]
    cmd=list(map(str,['bash','review/container.sh',g,mod]+args))
    h.mkdir(exist_ok=True,parents=True)
    (h/'cmd.json').write_text(json.dumps(cmd))
    with open(h/'stdout.log','a') as f:subprocess.run(cmd,env=dict(os.environ,REQUEST_CLASS=str(c),VARIANT=v,PREFIXES=json.dumps(prefixes or {})),stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':train(int(sys.argv[1]),'tinyimagenet',sys.argv[2],0,0,0)
