"""Bounded private tmpfs cache for exact seed-zero validation winners only."""
import fcntl,json,os,shutil,tempfile,uuid
from pathlib import Path
from contextlib import contextmanager
from .train import root,plan,key

@contextmanager
def memory():
    with (root/'reuse.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        flag=root/'reuse.id'
        if not flag.exists():flag.write_text(uuid.uuid4().hex)
        token=uuid.UUID(flag.read_text()).hex
        folder=Path('/dev/shm')/('jepa-'+token)
        folder.mkdir(mode=0o700,exist_ok=True)
        if folder.is_symlink() or folder.stat().st_uid!=os.getuid() or folder.stat().st_mode&0o077:
            raise PermissionError('private cache unavailable')
        yield folder

def retain(out):
    if out.name!='validation':return
    name=out.parent.name
    with memory() as folder:
        if (folder/name).exists():return
        usage=shutil.disk_usage(folder)
        avail=int(next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')).split()[1])*1024
        if usage.used>64*2**30 or usage.free<12*2**30 or avail<80*2**30:return
        tmp=Path(tempfile.mkdtemp(dir=folder))
        try:
            shutil.copyfile(root/'models'/name/'whole-jepa.pth.tar',tmp/'whole-jepa.pth.tar')
            shutil.copytree(out/'cache-probe',tmp/'cache-probe')
            tmp.rename(folder/name)
        finally:
            if tmp.exists():shutil.rmtree(tmp)

def prune(out):
    if out.name!='validation':return
    d,m=out.parent.name.split('-')[:2]
    with memory() as folder:
        done={}
        for i in range(9):
            name=key(d,m,0,0,i)
            p=root/'eval'/name/'validation'/'report.json'
            if p.exists():done[i]=json.loads(p.read_text())
        eligible=[i for i,r in done.items() if r['drop']<=plan['max_drop_pp']]
        top=min(eligible,key=lambda i:(-done[i]['score'],i%3,i//3),default=None)
        for i in done:
            path=folder/key(d,m,0,0,i)
            if i!=top and path.exists():shutil.rmtree(path)

def reuse(args):
    if args.seed!=0 or not args.name.endswith('-locked') or '-c0-s0-' not in args.name:return False
    from .worker import lock
    from cpt_jepa.upstream import sha256_file
    d,m=args.name.split('-')[:2]
    i=int(args.name.split('-')[-2][1:])
    if lock(d,m)!=i:raise RuntimeError('Holdout request does not match validation lock')
    name=key(d,m,0,0,i)
    with memory() as folder:
        src=folder/name
        if not src.exists():return False
        model=root/'models'/name;dest=root/'models'/args.name
        old=root/'eval'/name/'validation';new=root/'eval'/args.name/'holdout'
        r=json.loads((model/'report.json').read_text());v=json.loads((old/'report.json').read_text())
        assert r['checkpoint_sha256']==v['checkpoint_sha256'] and r['steps']==args.steps and r['lr']==args.lr and r['seed']==0
        assert r['name']==name and r['dataset']==d and v['request']==0 and v['partition']=='validation'
        weights=dest/'whole-jepa.pth.tar'
        shutil.copyfile(src/weights.name,weights)
        assert sha256_file(weights)==r['checkpoint_sha256']
        for file in ['loss.jsonl','deployed_heads.npz']:
            if (model/file).exists():shutil.copyfile(model/file,dest/file)
        new.mkdir(parents=True,exist_ok=True)
        shutil.copytree(src/'cache-probe',new/'cache-probe',dirs_exist_ok=True)
        shutil.copytree(old/'fitted',new/'fitted',dirs_exist_ok=True)
        r.update(name=args.name,checkpoint=str(weights),reused_from_validation=name)
        if 'output' in r:r.update(output=str(dest),variant='locked')
        tmp=dest/'report.tmp';tmp.write_text(json.dumps(r,indent=2));tmp.replace(dest/'report.json')
        shutil.rmtree(src)
    return True
