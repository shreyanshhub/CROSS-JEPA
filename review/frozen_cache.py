"""Reuse only frozen reference outputs for identical transformed inputs and masks."""
import hashlib,os,shutil,tempfile
from pathlib import Path
import numpy as np
import torch
from .reuse import memory
from cpt_jepa.foundation_runtime import PRISTINE_HASH

def signature(images,bank,offset,chunk,depths):
    h=hashlib.sha256()
    h.update(str((PRISTINE_HASH,torch.__version__,offset,chunk,depths,'bf16-v1')).encode())
    for t in (images,*bank.masks[0][0],*bank.masks[0][1]):
        a=t.detach().cpu().contiguous().numpy()
        h.update(str((a.shape,a.dtype.str)).encode());h.update(memoryview(a).cast('B'))
    return h.hexdigest()

class Reference:
    def __init__(self,enabled,chunk,depths):
        self.hits=self.misses=0
        self.chunk=chunk;self.depths=depths;self.directory=None
        if enabled:
            try:
                with memory() as folder:
                    self.directory=folder/'frozen-v1'
                    self.directory.mkdir(exist_ok=True)
            except OSError:self.directory=None
    def get(self,images,bank,offset,compute):
        if self.directory is None:return compute()
        digest=signature(images,bank,offset,self.chunk,self.depths)
        path=self.directory/(digest+'.npz')
        try:
            with np.load(path,allow_pickle=False) as z:
                out=z['values']
                if z['key'].item()!=digest or out.dtype!=np.float32 or out.shape[0]!=len(images):raise ValueError('cache mismatch')
            self.hits+=1
            if self.hits==1:print('Reusing identical frozen inputs and masks',flush=True)
            return torch.from_numpy(out).to(images.device)
        except FileNotFoundError:pass
        except (ValueError,OSError):return compute()
        self.misses+=1
        result=compute()
        assert not result.requires_grad
        if self.misses%32==1:
            files=list(self.directory.glob('*.npz'))
            if len(files)>1100:
                try:
                    for old in sorted(files,key=lambda p:p.stat().st_mtime)[:-1000]:old.unlink(missing_ok=True)
                except OSError:pass
        tmp=None
        try:
            if shutil.disk_usage(self.directory).free>24*2**30:
                with tempfile.NamedTemporaryFile(dir=self.directory,delete=False) as f:
                    tmp=Path(f.name)
                    np.savez(f,values=result.cpu().numpy(),key=digest)
                tmp.replace(path)
        except OSError:pass
        finally:
            if tmp is not None:tmp.unlink(missing_ok=True)
        return result
