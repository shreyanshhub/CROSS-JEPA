import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''):digest.update(part)
    return digest.hexdigest()


def benchmark(base_root,dataset):
    from cpt_jepa.benchmark_runtime import ManifestDataset
    base_root=Path(base_root);protocol=json.loads((base_root/'results/benchmark_protocol'/dataset/'protocol.json').read_text())
    manifest=base_root/protocol['manifest']
    if sha256(manifest)!=protocol['manifest_sha256']:raise RuntimeError('Benchmark manifest changed')
    value=json.loads(manifest.read_text());records=[]
    for record in value['records']:
        path=Path(record['path']);records.append(dict(record,path=str(path if path.is_absolute() else base_root/path)))
    return ManifestDataset(records,value['class_names']),protocol


def retained_ids(protocol,labels):
    selected=[int(i) for i in protocol['splits']['calibration'] if labels[int(i)]!=0]
    excluded=set().union(*(set(protocol['splits'][k]) for k in ['probe','validation','holdout']))
    if not selected or set(selected)&excluded:raise RuntimeError('Invalid retain-only training partition')
    return np.asarray(selected,dtype=np.int64)


def random_system(seed,device='cuda'):
    from cpt_jepa.upstream import IJepaAdapter
    from cpt_jepa.whole_jepa import WholeJEPA
    native=Path(__file__).resolve().parents[1]/'dependencies/ijepa'
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        encoder,predictor=IJepaAdapter(native).build('vit_huge',224,14,12,384)
    target=copy.deepcopy(encoder)
    for p in target.parameters():p.requires_grad=False
    return WholeJEPA(encoder,predictor,target).to(device)


def source_snapshot(out):
    root=Path(__file__).resolve().parents[1];files={}
    for folder in [root/'retain_jepa',root/'dependencies']:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and (p.suffix in ['.py','.yaml','.json','.md'] or p.name=='LICENSE'):
                files[str(p.relative_to(root))]=sha256(p)
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    write_json(Path(out)/'source-files.json',dict(sha256=identity,files=files))
    return identity


def erb(fa,ra):
    a=1-float(fa);b=float(ra)
    return 0. if a+b==0 else 2*a*b/(a+b)
