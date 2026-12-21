"""Before/after class accuracy with a common fixed source head and fresh probes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def accuracy(pred,labels,neighbors,forget=(0,)):
    f=np.isin(labels,forget);r=~f;n=np.isin(labels,neighbors)
    per_class={str(int(k)):float((pred[labels==k]==k).mean()) for k in np.unique(labels)}
    return dict(forget=float((pred[f]==labels[f]).mean()),retain=float((pred[r]==labels[r]).mean()),
        neighbor=float((pred[n]==labels[n]).mean()) if n.any() else None,overall=float((pred==labels).mean()),
        retain_macro=float(np.mean([v for k,v in per_class.items() if int(k) not in forget])),per_class=per_class,
        num_forget=int(f.sum()),num_retain=int(r.sum()))


def foundation_arrays(name):
    root=Path('results/foundation_audit')/name;report=json.loads((root/'report.json').read_text());values=[];ids=[];labels=[]
    for path in sorted((root/'cache-validation').glob('*.npz')):
        data=np.load(path)
        if data['checkpoint_sha256'].item()!=report['checkpoint_sha256']:raise RuntimeError('Classification cache checkpoint mismatch')
        values.append(data['profiles'][:,0]);ids.extend(data['ids'].tolist());labels.extend(data['labels'].tolist())
    predictions=np.load(root/'predictions.npz')
    if predictions['ids'].tolist()!=ids or predictions['labels'].tolist()!=labels:raise RuntimeError('Classification sample alignment mismatch')
    return report,np.concatenate(values),np.array(ids),np.array(labels),predictions['full_linear']


def paired_delta(before,after,labels,repetitions=2000):
    rng=np.random.default_rng(20261210);result={}
    for key,mask in [('forget',labels==0),('retain',labels!=0)]:
        values=(after[mask]==labels[mask]).astype(float)-(before[mask]==labels[mask]).astype(float)
        if np.all(values==values[0]):
            result[key]=dict(after_minus_before=float(values[0]),paired_image_bootstrap95=[float(values[0])]*2);continue
        samples=np.array([rng.choice(values,len(values),replace=True).mean() for _ in range(repetitions)])
        result[key]=dict(after_minus_before=float(values.mean()),paired_image_bootstrap95=np.quantile(samples,[.025,.975]).tolist())
    return result


def run(args):
    out=Path('artifacts/reports/classification');out.mkdir(parents=True,exist_ok=True)
    protocol=json.loads(Path('results/decouple/protocol.json').read_text());neighbors=protocol['neighbor_classes']
    source,original,source_ids,labels,source_fresh=foundation_arrays('original')
    head=np.load('results/foundation_audit/original/native_head.npz')
    if head['checkpoint_sha256'].item()!=source['checkpoint_sha256']:raise RuntimeError('Fixed classifier provenance mismatch')
    before=(original@head['weight'].T+head['bias']).argmax(1)
    if not np.array_equal(before,source_fresh):raise RuntimeError('Source fixed head does not match original accuracy')
    rows=[]
    for name in args.names:
        report,x,ids,y,fresh=foundation_arrays(name)
        if not np.array_equal(ids,source_ids) or not np.array_equal(y,labels):raise RuntimeError('Before/after validation mismatch')
        fixed=(x@head['weight'].T+head['bias']).argmax(1)
        receipt=dict(name=name,scale='official ViT-H/14',dataset='CIFAR100 development validation',checkpoint=report['checkpoint'],checkpoint_sha256=report['checkpoint_sha256'],
            source_checkpoint_sha256=source['checkpoint_sha256'],classifier='Common original 100-way linear classifier, fit before unlearning; separate freshly refitted linear probes',
            fixed_before=accuracy(before,y,neighbors),fixed_after=accuracy(fixed,y,neighbors),fresh_before=accuracy(source_fresh,y,neighbors),fresh_after=accuracy(fresh,y,neighbors),
            fixed_paired_delta=paired_delta(before,fixed,y),fresh_paired_delta=paired_delta(source_fresh,fresh,y),
            scope='Encoder classification via attached linear heads, not image generation. Development split; single seed. Accuracy suppression alone is not a deletion guarantee.')
        destination=Path('results/classification_audit')/name;destination.mkdir(parents=True,exist_ok=True)
        path=destination/'report.json'
        if not path.exists():
            np.savez_compressed(destination/'predictions.npz',ids=ids,labels=y,before=before,after=fixed,fresh_before=source_fresh,fresh_after=fresh)
            path.write_text(json.dumps(receipt,indent=2)+'\n')
        else:
            saved=json.loads(path.read_text())
            if saved['checkpoint_sha256']!=report['checkpoint_sha256']:raise RuntimeError('Classification receipt would overwrite another checkpoint')
        row=dict(name=name,checkpoint_sha256=report['checkpoint_sha256'],receipt=str(path))
        for key in ('fixed_before','fixed_after','fresh_before','fresh_after'):
            for metric in ('forget','retain','neighbor'):row[key+'_'+metric]=receipt[key][metric]
        rows.append(row)
    with (out/'vith-fa-ra.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# ViT-H classification accuracy','','CIFAR100 development validation; one seed. I-JEPA representations are classified by attached linear heads.','',
        '| Model | Fixed FA before → after | Fixed RA before → after | Fresh FA before → after | Fresh RA before → after |','|---|---:|---:|---:|---:|']
    for row in rows:
        entry=[row['name']]
        for prefix,metric in [('fixed','forget'),('fixed','retain'),('fresh','forget'),('fresh','retain')]:
            entry.append(f"{100*row[prefix+'_before_'+metric]:.2f}% → {100*row[prefix+'_after_'+metric]:.2f}%")
        lines.append('| '+' | '.join(entry)+' |')
    lines+=['','Baseline comparisons on three larger datasets are pending. Do not infer baseline failure or publication readiness from this development table.']
    (out/'FA_RA.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--names',nargs='+',required=True);run(parser.parse_args())
