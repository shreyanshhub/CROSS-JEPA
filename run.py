"""Replay one experiment at a time using the archived hyperparameters."""
import argparse
from pathlib import Path
import subprocess
import campaign as c

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["prepare","main","baseline","noRank","masks","attack","sequential","simultaneous","cost","alternate"])
    p.add_argument("dataset",choices=c.D)
    p.add_argument("--seed",type=int,choices=range(3),default=0)
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--budget",type=int,choices=[100,250],default=100)
    p.add_argument("--method",choices=["retain_ft","gradient_ascent","neggrad_plus","scrub","bad_teacher","salun","scar"])
    a=p.parse_args()
    c.Q.mkdir(exist_ok=True)
    c.T.gpu=a.gpu
    d,s=a.dataset,a.seed
    def run(module,*args):
        subprocess.run(["bash","gpu.sh",str(a.gpu),"cpt_jepa."+module,"--dataset",d,*args],check=True)
    if a.task=="prepare":
        run("benchmark_protocol")
        run("whole_classification","--name",d+"-original")
    elif a.task=="baseline":
        if not a.method:p.error("choose --method")
        (path,)=Path("logs/whole_baselines").glob(f"{d}-whole-{a.method}-*-s{s}-*/report.json")
        h=c.read(path)
        keys="name method steps lr seed forget_batch retain_batch microbatch alpha distill_weight optimizer weight_decay checkpoint_every target_blocks"
        args=[v for k in keys.split() if h.get(k) is not None for v in ("--"+k.replace("_","-"),str(h[k]))]
        run("whole_baselines",*args)
        name=h["name"]
        run("whole_classification","--name",name+"-holdout","--seed",str(s),"--partition","holdout","--method",a.method,"--checkpoint",f"results/whole_baselines/{name}/whole-jepa.pth.tar")
    elif a.task in ("sequential","simultaneous"):
        if d!="tinyimagenet":p.error("the ten-class protocol uses tinyimagenet")
        c.seq(s,a.task)
    elif a.task=="noRank":c.ablate(d,s,"noRank")
    elif a.task=="cost":c.cost(d,a.budget)
    else:getattr(c,a.task)(d,s)

if __name__=="__main__":
    main()
