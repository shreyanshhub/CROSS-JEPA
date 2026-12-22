"""Derive SCAR class statistics for a new deletion from source-only calibration."""
from pathlib import Path
import numpy as np
import torch
from cpt_jepa.foundation_runtime import PRISTINE_HASH
from cpt_jepa.scar_baseline import shrunk_correlation,mahalanobis

def select_classes(base,y,requested,ids):
    assert requested>0 and base['source_sha256']==PRISTINE_HASH and base['ids']==ids
    assert set(y)==set(range(base['means'].shape[1]+1))
    assert list(base['forget_ids'])==np.asarray(ids)[y==0].tolist()
    # Source file contains classes 1,...,K-1, in ascending order.
    return [int(c)-1 for c in sorted(set(y)-{0,requested})]

def subset(root,ids,y,requested):
    selected=np.isin(y,[0,requested]);chunks=[]
    for start in range(0,len(ids),16):
        keep=selected[start:start+16]
        if not keep.any():continue
        with np.load(root/'cache-calibration'/f'{start:06d}.npz') as z:
            assert z['ids'].tolist()==ids[start:start+16] and z['checkpoint_sha256'].item()==PRISTINE_HASH
            chunks.append(z['features'][keep])
    x=np.concatenate(chunks);assert len(x)==selected.sum()
    return x,y[selected]

def derive(root,ids,y,requested,device='cuda'):
    base=torch.load(root/'scar-statistics.pth.tar',map_location='cpu',weights_only=False,mmap=True)
    rows=select_classes(base,y,requested,ids)
    x,labels=subset(root,ids,y,requested)
    means=[];precisions=[];assignments=[]
    for b in range(3):
        zero=torch.tensor(x[labels==0,b],device=device)
        pm=torch.linalg.pinv(shrunk_correlation(torch.cov(zero.T)),hermitian=True).cpu()
        mu=zero.mean(0).cpu()
        fv=torch.tensor(x[labels==requested,b],device=device)
        parts=[]
        for k in range(0,len(rows)+1,8):
            indices=([None]+rows)[k:k+8]
            m=torch.stack([mu if t is None else base['means'][b,t] for t in indices])
            p=torch.stack([pm if t is None else base['precision'][b,t] for t in indices])
            parts.append(mahalanobis(fv,m.to(device),p.to(device)).cpu())
        winner=torch.cat(parts,1).argmin(1)
        # Retain only the matrices used by the new assignments.
        used,inverse=winner.unique(sorted=True,return_inverse=True)
        means.append(torch.stack([mu if i==0 else base['means'][b,rows[i-1]] for i in used.tolist()]))
        precisions.append(torch.stack([pm if i==0 else base['precision'][b,rows[i-1]] for i in used.tolist()]))
        assignments.append(inverse)
    return dict(means=means,precision=precisions,assignments=assignments,forget_ids=np.asarray(ids)[y==requested].tolist(),ids=ids,source_sha256=PRISTINE_HASH)
