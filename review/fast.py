"""GPU scheduling. Each LR has one writer. CPU readouts consume immutable feature shards."""
from .worker import *
def grouped(task):
    d,m,c,s,i,v=task
    return v=='full' and m!='scrub'
def paths(t):
    d,m,c,s,i,v=t
    if m=='historical':return root/'sensitivity'/(d+'-rank-s'+str(s))/'report.json'
    return report(key(*t),'validation' if v=='full' else 'holdout')
def needs_attack(t):return t[-1]=='locked' and t[2]==0 and t[1]!='source'
def ready(t):
    p=paths(t)
    return (p.exists() or p.with_name('features.json').exists()) and (not needs_attack(t) or (root/'attacks'/key(*t)/'weights'/'report.json').exists())
def group(t):
    if not grouped(t):return [t]
    d,m,c,s,i,v=t
    return [(d,m,c,s,j,v) for j in range(i//3*3,i//3*3+3)]
def process(g,t):
    d,m,c,s,i,v=t;n=key(*t);p=paths(t)
    part=p.parent.name
    def run(*args):
        with (root/'state'/(n+'.log')).open('a') as log:
            subprocess.run(list(map(str,['bash','review/container.sh',g,*args])),stdout=log,stderr=subprocess.STDOUT,check=True)
    if m=='historical':
        run('review.archive_cross',d,s)
        assert p.exists()
        return
    h=root/'models'/n
    if m!='source' and not (h/'report.json').exists():
        pending=[u for u in group(t) if not ready(u) and not (root/'models'/key(*u)/'report.json').exists()]
        assert t==pending[0]
        prefixes={plan['steps'][u[4]%3]:key(*u) for u in pending[:-1]}
        print(time.ctime(),'train',key(*pending[-1]),prefixes,flush=True)
        train(g,*pending[-1],prefixes=prefixes)
        for u in pending:
            r=json.loads((root/'models'/key(*u)/'report.json').read_text())
            assert r['name']==key(*u) and r['steps']==plan['steps'][u[4]%3] and r['lr']==plan['lr'][u[4]//3]
    manifest=p.with_name('features.json')
    if not manifest.exists() and not p.exists():
        run('review.eval',n,d,c,part,int(part=='holdout' and c==0),'stage')
    a=json.loads((manifest if manifest.exists() else p).read_text())
    assert a['name']==n
    if needs_attack(t):
        dest=root/'attacks'/n/'weights'
        run('review.recover','--dataset',d,'--method',m,'--seed',s,'--attack-seed',s,'--microbatch',4,'--checkpoint',h/'whole-jepa.pth.tar','--output',dest)
        r=json.loads((dest/'report.json').read_text())
        assert set(r['curve'])=={'0','5','10','25','100'} and r['initial_checkpoint_sha256']==a['checkpoint_sha256']
    for file in ['whole-jepa.pth.tar','saliency.pth.tar']:(h/file).unlink(missing_ok=True)
    if m=='scar' and c:(root/'scar'/d/f'scar-{c}.pth.tar').unlink(missing_ok=True)
def main(g):
    state=root/'state'
    guard=(state/f'gpu{g}.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        disk=shutil.disk_usage(root).free/2**30
        if (root/'stop_fast').exists():return
        if (root/'pause_fast').exists() or free<34500 or disk<6:
            time.sleep(5);continue
        def stored(t):return (root/'models'/key(*t)/'whole-jepa.pth.tar').exists()
        for t in sorted(queue(),key=lambda u:not stored(u)):
            if (state/(key(*t)+'.legacy')).exists() or ready(t) or (not stored(t) and disk<32):continue
            n=key(*t);tag=key(*group(t)[0])
            bad=state/(tag+'.failed')
            if bad.exists() or (state/(n+'.failed')).exists():continue
            with (state/(tag+'.fastlock')).open('a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if ready(t) or bad.exists():continue
                if grouped(t) and any(not ready(u) for u in group(t) if u[4]<t[4]):continue
                print(time.ctime(),n,'start',flush=True)
                try:
                    process(g,t)
                    print(time.ctime(),n,'GPU done',flush=True)
                except Exception:
                    bad.write_text(traceback.format_exc());traceback.print_exc()
                    if len(list(state.glob('*.failed')))>=3:(root/'pause_fast').touch()
                break
        else:time.sleep(12)
if __name__=='__main__':main(int(sys.argv[1]))
