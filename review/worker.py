import fcntl,shutil,time,traceback
from .train import *
from .attacks import attack
def report(n,part):return root/'eval'/n/part/'report.json'
def lock(d,m):
    files=[report(key(d,m,0,0,i),'validation') for i in range(9)]
    if not all(f.exists() for f in files):return
    rows=[json.loads(f.read_text()) for f in files]
    for i,r in enumerate(rows):
        assert r['name']==files[i].parents[1].name and r['partition']=='validation' and r['grid']==rows[0]['grid']
    valid=[i for i,r in enumerate(rows) if r['drop']<=plan['max_drop_pp']]
    return min(valid,key=lambda i:(-rows[i]['score'],i%3,i//3)) if valid else -1
def queue():
    methods=plan['methods'][:8]
    for d,classes in plan['classes'].items():
        yield d,'source',0,0,0,'locked'
        for group in [methods[:5],methods[5:]]:
            for i in range(9):
                for m in group:yield d,m,0,0,i,'full'
            for s in plan['original_seeds']:
                for m in group:
                    i=lock(d,m)
                    if i is not None and i>=0:yield d,m,0,s,i,'locked'
        i=lock(d,'cross')
        if i is not None and i>=0:
            for v in ['context','predictor','target']:yield d,'cross',0,0,i,v
        for s in plan['original_seeds']:yield d,'historical',0,s,0,'repeat'
        for c in list(classes)[1:]:
            for m in methods[:5]:
                i=lock(d,m)
                if i is not None and i>=0:yield d,m,int(c),0,i,'locked'
    for d in plan['classes']:
        for i in range(9):yield d,'sure',0,0,i,'full'
        i=lock(d,'sure')
        if i is not None and i>=0:
            for s in plan['original_seeds']:yield d,'sure',0,s,i,'locked'
    for d,classes in plan['classes'].items():
        i=lock(d,'cross')
        if i is not None and i>=0:
            for c in list(classes)[1:4]:
                for v in 'same rho0 rho1 linear uniform nommd noloo nomargin noce frozen'.split():yield d,'cross',int(c),0,i,v
def run(g):
    state=root/'state';state.mkdir(exist_ok=True)
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        if (root/'pause_workers').exists() or free<34500 or shutil.disk_usage(root).free<21*2**30:
            time.sleep(20);continue
        for task in queue():
            d,m,c,s,i,v=task;n=key(*task);part='validation' if v=='full' else 'holdout'
            receipt=report(n,part);bad=state/(n+'.failed')
            if m=='historical':receipt=root/'sensitivity'/(d+'-rank-s'+str(s))/'report.json'
            if bad.exists() or (receipt.exists() and (c!=0 or v!='locked' or m=='source' or (root/'attacks'/n/'weights'/'report.json').exists())):continue
            with (state/(n+'.lock')).open('a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if bad.exists() or (receipt.exists() and (c!=0 or v!='locked' or m=='source' or (root/'attacks'/n/'weights'/'report.json').exists())):continue
                print(time.ctime(),n,'start',flush=True)
                try:
                    if m=='historical':
                        with (state/(n+'.log')).open('a') as log:
                            subprocess.run(['bash','review/container.sh',str(g),'review.archive_cross',d,str(s)],stdout=log,stderr=subprocess.STDOUT,check=True)
                        assert receipt.exists()
                        break
                    if m!='source':train(g,*task)
                    if not receipt.exists():
                        with (state/(n+'.log')).open('a') as log:
                            subprocess.run(['bash','review/container.sh',str(g),'review.eval',n,d,str(c),part,str(int(part=='holdout' and c==0))],stdout=log,stderr=subprocess.STDOUT,check=True)
                    assert json.loads(receipt.read_text())['name']==n
                    if c==0 and v=='locked' and m!='source':attack(g,n,d,m,s,receipt)
                    for file in ['whole-jepa.pth.tar','saliency.pth.tar']:
                        (root/'models'/n/file).unlink(missing_ok=True)
                    if m=='scar' and c:(root/'scar'/d/f'scar-{c}.pth.tar').unlink(missing_ok=True)
                    for cache in receipt.parent.glob('cache-*'):shutil.rmtree(cache)
                    print(time.ctime(),n,'done',flush=True)
                except Exception:
                    bad.write_text(traceback.format_exc());traceback.print_exc()
                    if len(list(state.glob('*.failed')))>=3:(root/'pause_workers').touch()
                break
        else:time.sleep(45)
if __name__=='__main__':run(int(sys.argv[1]))
