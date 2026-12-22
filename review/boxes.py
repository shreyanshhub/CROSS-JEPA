"""Tiny ImageNet inclusive pixel bounds through resize(256) and center crop(224)."""
import json
from pathlib import Path
import numpy as np

def masks(box,index):
    x,y,r,b=box
    if not (0<=x<=r<=63 and 0<=y<=b<=63):return None
    # An extra two input pixels on either side cover the bicubic footprint.
    left,top,right,bottom=4*x-16,4*y-16,4*(r+1)-16,4*(b+1)-16
    X=np.tile(np.arange(16),16)*14;Y=np.repeat(np.arange(16),16)*14
    fg=np.where((X>=left)&(Y>=top)&(X+14<=right)&(Y+14<=bottom))[0]
    bg=np.where((X+14<=left-8)|(X>=right+8)|(Y+14<=top-8)|(Y>=bottom+8))[0]
    if len(bg)<20 or len(fg)<8:return None
    def blocks(ids):
        ok=np.zeros(256,bool);ok[ids]=True
        anchors=ids[(ids%16!=15)&(ids<240)]
        candidates=anchors[:,None]+[0,1,16,17]
        return candidates[ok[candidates].all(1)]
    f,g=blocks(fg),blocks(bg)
    if not len(f) or not len(g):return None
    rng=np.random.default_rng(22000+index)
    obj=f[rng.integers(len(f))];back=g[rng.integers(len(g))]
    surroundings=rng.permutation(np.setdiff1d(bg,back))[:16]
    visible=np.r_[surroundings[:12],rng.permutation(np.setdiff1d(fg,obj))[:4]]
    return np.stack([np.r_[np.sort(cx),tar] for cx,tar in [(surroundings,obj),(visible,obj),(visible,back)]])
def build():
    root=Path('data/large/tiny-imagenet-200')
    boxes={}
    for path in [root/'val/val_annotations.txt',*sorted(root.glob('train/*/*_boxes.txt'))]:
        for line in path.read_text().splitlines():
            a=line.split();boxes[a[0]]=list(map(int,a[-4:]))
    p=json.load(open('results/benchmark_protocol/tinyimagenet/protocol.json'))
    rows=json.load(open(p['manifest']))['records']
    stats={}
    for part in ['probe','holdout']:
        ids=[];support=[];labels=[];missing=0
        for i in p['splits'][part]:
            box=boxes.get(Path(rows[i]['path']).name)
            if box is None:missing+=1;continue
            a=masks(box,i)
            if a is None:continue
            ids.append(i);labels.append(rows[i]['label']);support.append(a)
        stats[part]=dict(total=len(p['splits'][part]),missing=missing,used=len(ids),counts=np.bincount(labels,minlength=200).tolist())
        np.savez('review_run/'+part+'-boxes.npz',ids=ids,masks=np.array(support),labels=labels)
        print(part,len(ids),missing,min(stats[part]['counts']),stats[part]['counts'][0])
    Path('review_run/coverage.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':build()
