"""Freeze stable, disjoint benchmark IDs before any unlearning outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TARGETS={'tinyimagenet':'n01443537','food101':'pizza','sun397':'church/outdoor'}


def partition(records,num_classes,dataset,seed):
    rng=np.random.default_rng(seed);splits={k:[] for k in ('calibration','probe','validation','holdout','anchors')}
    for label in range(num_classes):
        train=np.array([i for i,r in enumerate(records) if r['label']==label and r['origin']=='train']);rng.shuffle(train)
        hold=[i for i,r in enumerate(records) if r['label']==label and r['origin']=='test']
        if dataset=='sun397':
            n=len(train);probe=validation=n//5;test=n//5
            splits['probe'].extend(train[:probe].tolist());splits['validation'].extend(train[probe:probe+validation].tolist())
            splits['holdout'].extend(train[probe+validation:probe+validation+test].tolist());splits['calibration'].extend(train[probe+validation+test:].tolist())
        else:
            if len(train)<150:raise ValueError('Insufficient source training images')
            splits['probe'].extend(train[:50].tolist());splits['validation'].extend(train[50:100].tolist());splits['calibration'].extend(train[100:].tolist());splits['holdout'].extend(hold)
    groups=[set(splits[k]) for k in ('calibration','probe','validation','holdout')]
    if sum(map(len,groups))!=len(set.union(*groups)):raise RuntimeError('Benchmark split overlap')
    if set.union(*groups)!=set(range(len(records))):raise RuntimeError('Unassigned benchmark image')
    return splits


def run(args):
    out=Path('results/benchmark_protocol')/args.dataset
    if (out/'protocol.json').exists():print((out/'summary.json').read_text());return
    root=Path('data/large');records=[];target=TARGETS[args.dataset]
    if args.dataset=='tinyimagenet':
        base=root/'tiny-imagenet-200';names=sorted((base/'wnids.txt').read_text().split())
        for name in names:
            for path in sorted((base/'train'/name/'images').glob('*.JPEG')):records.append(dict(path=str(path),class_name=name,origin='train'))
        for line in (base/'val/val_annotations.txt').read_text().splitlines():
            file,name,*_=line.split();records.append(dict(path=str(base/'val/images'/file),class_name=name,origin='test'))
    elif args.dataset=='food101':
        base=root/'food-101';names=sorted(json.loads((base/'meta/train.json').read_text()))
        for part,origin in [('train','train'),('test','test')]:
            metadata=json.loads((base/f'meta/{part}.json').read_text())
            for name,paths in sorted(metadata.items()):
                records.extend(dict(path=str(base/'images'/(p+'.jpg')),class_name=name,origin=origin) for p in sorted(paths))
    else:
        base=root/'SUN397';names=sorted(line.strip()[3:] for line in (base/'ClassName.txt').read_text().splitlines())
        ignored={'c/church/outdoor/sun_bhenjvsvrtumjuri.jpg','t/track/outdoor/sun_aophkoiosslinihb.jpg'}
        for path in sorted(base.rglob('sun_*.jpg')):
            relative=path.relative_to(base)
            if str(relative) in ignored:continue
            records.append(dict(path=str(path),class_name='/'.join(relative.parts[1:-1]),origin='train'))
    if target not in names:raise ValueError(f'Predeclared target absent: {target}')
    names=[target]+[name for name in names if name!=target];mapping={name:i for i,name in enumerate(names)}
    for row in records:row['label']=mapping[row['class_name']]
    records.sort(key=lambda row:row['path'])
    if len({r['path'] for r in records})!=len(records):raise RuntimeError('Repeated benchmark path')
    splits=partition(records,len(names),args.dataset,args.seed);out.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(dict(dataset=args.dataset,class_names=names,records=records),sort_keys=True,separators=(',',':'))+'\n'
    (out/'manifest.json').write_text(payload);digest=hashlib.sha256(payload.encode()).hexdigest()
    protocol=dict(dataset=args.dataset,seed=args.seed,manifest=str(out/'manifest.json'),manifest_sha256=digest,
        target_class=target,forget_class=0,class_names=names,num_classes=len(names),splits=splits,neighbor_classes=[],
        neighbor_selection='To be frozen from source probe-class centroids before unlearning; no validation outcomes',
        holdout_policy='No holdout images select hyperparameters. Food101 official test and TinyImageNet labelled official validation used as holdout; SUN397 uses custom stratified split, not official partition results.',
        scientific_scope='Transfer concept erasure from official ImageNet-pretrained I-JEPA; no target-dataset encoder training-data deletion claim')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    summary=dict(dataset=args.dataset,target_class=target,num_classes=len(names),images=len(records),splits={k:len(v) for k,v in splits.items()},manifest_sha256=digest)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=list(TARGETS),required=True);p.add_argument('--seed',type=int,default=20261210);run(p.parse_args())
