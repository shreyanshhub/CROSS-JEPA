"""Read-only external dataset inventory and content-hashed, class-stratified split."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def run(args):
    out=Path(args.out)
    if out.exists():print(out.with_suffix('.summary.json').read_text());return
    rows=[];seen={};classes={}
    for name,root in (('imagenet-r',Path(args.imagenet_r)),('imagenet-a',Path(args.imagenet_a))):
        counts=Counter()
        for folder in sorted(root.iterdir()):
            if not folder.is_dir() or not folder.name.startswith('n'):continue
            images=[]
            for path in sorted(folder.rglob('*')):
                if path.is_file() and path.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.webp'):
                    content=digest(path);relative=str(path.relative_to(root))
                    # Partition identical content identically, including across
                    # datasets. Hash buckets avoid duplicate cross-role leakage.
                    assignment=int(hashlib.sha256(f'{args.seed}:{content}'.encode()).hexdigest()[:16],16)%10
                    role='unlearning_calibration' if assignment<4 else 'probe' if assignment<6 else 'validation' if assignment<8 else 'holdout'
                    duplicate_of=seen.get(content);seen.setdefault(content,f'{name}/{relative}')
                    images.append(dict(dataset=name,relative_path=relative,wnid=folder.name,sha256=content,bytes=path.stat().st_size,role=role,duplicate_of=duplicate_of))
                    counts[role]+=1
            rows.extend(images)
        classes[name]=dict(images=sum(counts.values()),roles=dict(counts),classes=len({r['wnid'] for r in rows if r['dataset']==name}))
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary=out.with_suffix('.tmp');temporary.write_text(json.dumps(dict(seed=args.seed,
        operation='Metadata/content inventory only; no model outcomes inspected',
        split_rule='Content hash buckets: calibration40/probe20/validation20/holdout20 percent in expectation within each class; identical bytes share role',
        source_roots=dict(imagenet_r=args.imagenet_r,imagenet_a=args.imagenet_a),images=rows),indent=2)+'\n');temporary.replace(out)
    summary=dict(manifest=str(out),sha256=digest(out),seed=args.seed,datasets=classes,duplicate_files=sum(r['duplicate_of'] is not None for r in rows),
        constraint='Holdout never used for method or target selection. OOD baseline data restricted to calibration only. Other-repository usage of these public datasets does not make this a new benchmark.')
    out.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--imagenet-r',required=True);parser.add_argument('--imagenet-a',required=True)
    parser.add_argument('--out',default='artifacts/data/external-splits-v1.json');parser.add_argument('--seed',type=int,default=20261209);run(parser.parse_args())
