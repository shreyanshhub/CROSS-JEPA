from .train import *
def attack(g,n,d,m,s,receipt):
    directory=receipt.parent;dest=root/'attacks'/n
    args=['--dataset',d,'--method',m,'--seed',str(s)]
    source='original' if m=='source' else str(root/'models'/n/'whole-jepa.pth.tar')
    for module,settings in [('attack_jepa.evaluate',['--probe',directory/'cache-probe','--holdout',directory/'cache-holdout','--receipt',receipt,'--output',dest/'nonlinear']),('review.recover',['--attack-seed',str(s),'--checkpoint',source,'--output',dest/'weights'])]:
        subprocess.run(list(map(str,['bash','review/container.sh',g,module]+args+settings)),check=True)
    r=json.loads((dest/'weights'/'report.json').read_text())
    assert set(r['curve'])=={'0','5','10','25','100'}
    assert r['initial_checkpoint_sha256']==json.loads(receipt.read_text())['checkpoint_sha256']
