"""Fit independent heads while GPUs continue training. Never select on a partial fit."""
from .train import *
import fcntl,shutil,time,traceback
def process(path):
    a=json.loads(path.read_text());n=a['name'];out=path.parent;state=root/'state'
    done=out/'cpu.done';bad=state/(n+'.failed')
    if done.exists() or bad.exists():return False
    with (out/'cpu.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        if done.exists() or bad.exists():return False
        try:
            with (state/(n+'.fit.log')).open('a') as f:
                def run(*args):
                    subprocess.run(list(map(str,['bash','review/container.sh','cpu',*args])),stdout=f,stderr=subprocess.STDOUT,check=True)
                if not (out/'report.json').exists():run('review.eval','finish',path)
                if a['spatial'] and n.endswith('-locked') and '-source-' not in n:
                    method=n.split('-')[1];seed=int(n.split('-')[3][1:])
                    run('attack_jepa.evaluate','--dataset',a['dataset'],'--method',method,'--seed',seed,'--probe',out/'cache-probe','--holdout',out/'cache-holdout','--receipt',out/'report.json','--output',root/'attacks'/n/'nonlinear')
            assert json.loads((out/'report.json').read_text())['checkpoint_sha256']==a['checkpoint_sha256']
            done.touch()
            for cache in out.glob('cache-*'):shutil.rmtree(cache)
            for z in out.glob('object-*.npz'):z.unlink()
            print(time.ctime(),n,'fitted',flush=True)
        except Exception:
            bad.write_text(traceback.format_exc());traceback.print_exc()
            if len(list(state.glob('*.failed')))>=3:(root/'pause_fast').touch()
        return True
if __name__=='__main__':
    while True:
        for path in sorted((root/'eval').glob('*/*/features.json'),key=lambda p:p.stat().st_mtime):
            if process(path):break
        else:time.sleep(10)
