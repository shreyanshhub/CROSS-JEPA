"""Overlap CPU image transforms with inference without changing the batches or masks."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
import hashlib
import torch
import numpy as np
from cpt_jepa.whole_jepa import system_profiles
from cpt_jepa.benchmark_runtime import clean_batch

@torch.no_grad()
def embeddings(system,ds,ids,out,digest,bank,batch_size=16):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    geometry=hashlib.sha256(str((bank.receipt(),(0,1),repr(ds.transform),getattr(ds,'classes',None))).encode()).hexdigest()
    def load(offset):
        selected=ids[offset:offset+batch_size]
        path=out/f'{offset:06d}.npz'
        if path.exists():
            with np.load(path) as z:
                if z['checkpoint_sha256'].item()!=digest or z['ids'].tolist()!=selected or z['geometry'].item()!=geometry:
                    raise RuntimeError('Cache mismatch')
                return path,selected,None,z['features']
        return path,selected,clean_batch(ds,selected,device='cpu').pin_memory(),None
    def save(path,selected,x):
        if not np.isfinite(x).all():raise RuntimeError('Nonfinite feature')
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as stream:np.savez(stream,features=x,ids=selected,checkpoint_sha256=digest,geometry=geometry)
        tmp.replace(path)
    with ThreadPoolExecutor(2) as io,ThreadPoolExecutor(1) as disk:
        offsets=iter(range(0,len(ids),batch_size))
        pending=deque(io.submit(load,k) for _,k in zip(range(4),offsets))
        saved=None;count=0
        while pending:
            path,selected,images,x=pending.popleft().result()
            k=next(offsets,None)
            if k is not None:pending.append(io.submit(load,k))
            if images is not None:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    x=system_profiles(system,images.cuda(non_blocking=True),(0,1),bank,depths=False).float().cpu().numpy()
                if saved is not None:saved.result()
                saved=disk.submit(save,path,selected,x)
            if count%1024==0:print('features',count+len(x),len(ids),flush=True)
            count+=len(x)
        if saved is not None:saved.result()
        assert count==len(ids)
