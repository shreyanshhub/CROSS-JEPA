"""Refresh tables only after a new evaluation has been saved."""
from .worker import queue,root,report,key,lock,plan
import subprocess,time
if __name__=='__main__':
    last=None
    while True:
        files=sorted(str(f) for f in (root/'eval').glob('*/*/report.json'))
        if files!=last:
            subprocess.run(['bash','review/container.sh','cpu','review.summarize'],check=True)
            print(time.ctime(),len(files),'evaluation reports',flush=True)
            last=files
        if all(lock(d,m) is not None for d in plan['classes'] for m in plan['methods'][:9]):
            if all(report(key(*t),'validation' if t[-1]=='full' else 'holdout').exists() for t in queue() if t[1]!='historical'):break
        time.sleep(180)
