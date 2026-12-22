"""Skip random fills only inside the strict full-state checkpoint loader."""
from unittest.mock import patch
from contextlib import ExitStack
import torch
from cpt_jepa.whole_jepa import load_system as original
from cpt_jepa.upstream import IJepaAdapter

def load_system(checkpoint='original',device='cuda'):
    IJepaAdapter()
    from src import helper
    from src.models import vision_transformer as vit
    # The upstream builder is single-threaded. All parameters are overwritten by
    # strict state loading. Initialization of random teachers remains unchanged.
    from cpt_jepa import whole_jepa
    from pathlib import Path
    digest=whole_jepa.sha256_file
    hashes={}
    def once(path):
        p=Path(path).resolve()
        before=p.stat()
        def stamp(st):return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns
        if p not in hashes:
            hashes[p]=(stamp(before),digest(p))
        identity,result=hashes[p]
        if stamp(p.stat())!=identity:raise RuntimeError('Checkpoint changed while loading')
        return result
    with ExitStack() as scoped:
        scoped.enter_context(patch.object(whole_jepa,'sha256_file',once))
        for module in (helper,vit):
            scoped.enter_context(patch.object(module,'trunc_normal_',lambda x,*args,**kw:x))
        scoped.enter_context(patch.object(torch.nn.Linear,'reset_parameters',lambda self:None))
        return original(checkpoint,device)

if __name__=='__main__':
    import time
    torch.set_num_threads(4)
    for fun in (original,load_system):
        start=time.monotonic()
        model,meta=fun(device='cpu')
        print('elapsed',fun.__module__,time.monotonic()-start,flush=True)
        if fun is original:
            baseline=model;ref=meta
        else:
            assert meta==ref
            a=baseline.state_dict();b=model.state_dict()
            assert a.keys()==b.keys()
            for k in a:assert torch.equal(a[k],b[k]),k
            print('identical tensors',len(a),flush=True)
