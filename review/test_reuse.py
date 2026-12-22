"""Isolated cache and eligibility tests, without training weights."""
import json,os,tempfile,shutil
from pathlib import Path
from argparse import Namespace
from . import reuse,worker
from .train import key
from cpt_jepa.upstream import sha256_file
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp);reuse.root=worker.root=root
    with reuse.memory() as mem:pass
    try:
        for i in range(9):
            n=key('tinyimagenet','cross',0,0,i)
            model=root/'models'/n;model.mkdir(parents=True)
            w=model/'whole-jepa.pth.tar';w.write_bytes(str(i).encode())
            out=root/'eval'/n/'validation';(out/'cache-probe').mkdir(parents=True);(out/'fitted').mkdir()
            r=dict(name=n,dataset='tinyimagenet',request=0,partition='validation',seed=0,steps=[40,100,160][i%3],lr=[3e-6,1e-5,3e-5][i//3],score=40+i,grid=[1],drop=4 if i==8 else 1,checkpoint_sha256=sha256_file(w))
            (model/'report.json').write_text(json.dumps(r))
            reuse.retain(out)
            (out/'report.json').write_text(json.dumps(r))
            reuse.prune(out)
        assert len(list(mem.iterdir()))==1
        n=key('tinyimagenet','cross',0,0,7,'locked')
        (root/'models'/n).mkdir()
        assert reuse.reuse(Namespace(name=n,seed=0,steps=100,lr=3e-5))
        assert (root/'models'/n/'whole-jepa.pth.tar').read_bytes()==b'7'
        print('Passed eligibility, pruning, digest and exact seed-zero reuse')
    finally:shutil.rmtree(mem)
