import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from . import worker
from .summarize import metrics
class Tests(unittest.TestCase):
    def test_lock(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(worker,'root',Path(tmp)):
            def put(i,score,drop):
                n=worker.key('tinyimagenet','cross',0,0,i)
                p=worker.report(n,'validation');p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(dict(name=n,score=score,drop=drop,partition='validation',grid=[.1])))
            choice=lambda:worker.lock('tinyimagenet','cross')
            for i in range(8):put(i,91,3.001)
            self.assertIsNone(choice())
            put(8,100,4);self.assertEqual(choice(),-1)
            put(1,50,3);put(3,50,3);self.assertEqual(choice(),3)
            put(0,50,3);self.assertEqual(choice(),0)
            put(7,51,2);self.assertEqual(choice(),7)
    def test_evidence(self):
        for f in Path('review/evidence/eval').glob('*/*/report.json'):
            r=json.loads(f.read_text());metrics(r)
            if '-source-' in r['name']:
                for row in r['branches'].values():self.assertEqual(row['before'],row['fresh'])
                for row in r['fidelity'].values():
                    for k in ['cos','nl2']:self.assertEqual(row['source_'+k],row['edited_'+k])
    def test_plan(self):
        for labels in worker.plan['classes'].values():
            self.assertEqual(len(set(labels.values())),11)
            self.assertEqual(next(iter(labels)),'0')
        self.assertEqual(len(set(worker.plan['lr']))*len(set(worker.plan['steps'])),9)
if __name__=='__main__':unittest.main()
