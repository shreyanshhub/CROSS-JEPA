"""Equivalent probe fits, parallel components, and probe-only fitted-model reuse."""
import fcntl
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROTOCOL=dict(schema='exact-probe-v1',C=[.1,1.,10.],selection_fraction=.2,
              split_seed=829,model_seed=0,selection_max_iter=2000,final_max_iter=3000)


def identity(features,labels,ids,checkpoint_sha256):
    """Holdout data never participates in the fitted-probe cache identity."""
    digest=hashlib.sha256(json.dumps(dict(protocol=PROTOCOL,checkpoint=checkpoint_sha256,
        numpy=np.__version__,sklearn=sklearn.__version__),sort_keys=True).encode())
    for value in [features,labels,np.asarray(ids,dtype=np.int64)]:
        array=np.ascontiguousarray(value)
        digest.update(str((array.shape,array.dtype.str)).encode());digest.update(array.tobytes())
    return digest.hexdigest()


def fit_probe(features,labels):
    """Same split, scaling, C grid, tie-breaking and solver as selected_linear."""
    fit,selection=train_test_split(np.arange(len(labels)),test_size=.2,stratify=labels,random_state=829)
    scaler=StandardScaler().fit(features[fit]);xf=scaler.transform(features[fit]);xs=scaler.transform(features[selection])
    scores=[]
    for c in PROTOCOL['C']:
        model=LogisticRegression(C=c,max_iter=2000,random_state=0).fit(xf,labels[fit])
        scores.append(float((model.predict(xs)==labels[selection]).mean()))
    selected=PROTOCOL['C'][int(np.argmax(scores))]
    scaler=StandardScaler().fit(features)
    model=LogisticRegression(C=selected,max_iter=3000,random_state=0).fit(scaler.transform(features),labels)
    result=dict(selected_C=selected,selection_scores=scores,converged=bool(model.n_iter_.max()<3000))
    return result,scaler,model


def _save(path,models,digest):
    values=dict(identity=np.asarray(digest),protocol=np.asarray(json.dumps(PROTOCOL,sort_keys=True)))
    for i,(result,scaler,model) in enumerate(models):
        prefix=f'b{i}_';values[prefix+'result']=np.asarray(json.dumps(result,sort_keys=True))
        for key in ['mean_','scale_','var_','n_samples_seen_']:
            values[prefix+'scaler_'+key]=getattr(scaler,key)
        for key in ['coef_','intercept_','classes_','n_iter_']:
            values[prefix+'model_'+key]=getattr(model,key)
        values[prefix+'width']=np.asarray(model.n_features_in_)
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**values)
    temporary.replace(path)


def _load(path,digest,count):
    models=[]
    with np.load(path,allow_pickle=False) as values:
        if values['identity'].item()!=digest:raise RuntimeError('Fitted probe cache identity mismatch')
        for i in range(count):
            prefix=f'b{i}_';result=json.loads(values[prefix+'result'].item())
            scaler=StandardScaler();model=LogisticRegression(C=result['selected_C'],max_iter=3000,random_state=0)
            for key in ['mean_','scale_','var_','n_samples_seen_']:setattr(scaler,key,values[prefix+'scaler_'+key])
            for key in ['coef_','intercept_','classes_','n_iter_']:setattr(model,key,values[prefix+'model_'+key])
            scaler.n_features_in_=model.n_features_in_=int(values[prefix+'width'].item())
            models.append((result,scaler,model))
    return models


def fitted_readouts(probe,labels,evaluation,ids,checkpoint_sha256,cache_dir,workers=3):
    """Return identical fitted probes/predictions without redundant final fits.

    Cache selection uses probe features/labels/IDs and the checkpoint, never
    validation or holdout labels. Each component has the original independent fit.
    """
    if probe.ndim!=3 or evaluation.shape[1:]!=probe.shape[1:]:raise ValueError('Probe/readout geometry mismatch')
    digest=identity(probe,labels,ids,checkpoint_sha256)
    directory=Path(cache_dir);directory.mkdir(parents=True,exist_ok=True)
    path=directory/(digest+'.npz')
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        reused=path.exists()
        if reused:models=_load(path,digest,probe.shape[1])
        else:
            with ThreadPoolExecutor(max_workers=min(workers,probe.shape[1])) as pool:
                models=list(pool.map(lambda i:fit_probe(probe[:,i],labels),range(probe.shape[1])))
            _save(path,models,digest)
    def predict(item):
        i,(result,scaler,model)=item
        fresh=model.predict(scaler.transform(evaluation[:,i]))
        weight=model.coef_/scaler.scale_;bias=model.intercept_-weight@scaler.mean_
        return dict(**result,weight=weight,bias=bias,fresh=fresh)
    with ThreadPoolExecutor(max_workers=min(workers,len(models))) as pool:
        readouts=list(pool.map(predict,enumerate(models)))
    return readouts,dict(cache=str(path),identity=digest,reused=reused,workers=min(workers,len(models)),
        fitted_on='Original probe partition only; disjoint 20% probe selection; no held-out labels',protocol=PROTOCOL)
