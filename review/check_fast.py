"""Replay the archived source feature shards through the asynchronous evaluator."""
import tempfile,os
from pathlib import Path
from . import eval as ev
from cpt_jepa.foundation_runtime import PRISTINE_HASH
def main():
    real=ev.root.resolve();d='tinyimagenet';n=d+'-source-c0-s0-i0-locked'
    before=ev.json.loads((real/'eval'/n/'holdout'/'report.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        ev.root=Path(tmp)
        (ev.root/'source').symlink_to(real/'source')
        out=ev.root/'eval'/n/'holdout';out.mkdir(parents=True)
        for k,suffix in [('holdout','-holdout'),('probe','')]:
            (out/('cache-'+k)).symlink_to(Path('/base/results/whole_classification')/(d+'-original'+suffix)/('cache-'+k))
        ev.save(out/'features.json',dict(name=n,dataset=d,request=0,partition='holdout',checkpoint_sha256=PRISTINE_HASH,spatial=False))
        ev.finish(out/'features.json')
        r=ev.json.loads((out/'report.json').read_text())
        assert r['branches']==before['branches'],(r['branches'],before['branches'])
        print('Source replay matches all branches',r['score'])
if __name__=='__main__':main()
