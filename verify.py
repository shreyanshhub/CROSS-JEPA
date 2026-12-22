"""Recompute the historical comparison from the held-out readouts with the Python standard library."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from compare import read, metrics

def historical():
    base = Path(__file__).resolve().parent / "logs" / "whole_classification"
    groups = defaultdict(dict)
    for path in sorted(base.glob("*-holdout/report.json")):
        if not path.parent.name.endswith("mainv2-holdout") and "-rank-s" not in path.parent.name:
            continue
        report = read(path)
        assert report["partition"] == "holdout"
        assert set(report["readouts"]) == {"target", "context", "predictor"}
        dataset, method, seed = (report[k] for k in ("dataset","method","seed"))
        group = "v2" if "-rank-s" in path.parent.name else "whole_baselines"
        training = read(base.parent / group / path.parent.name.removesuffix("-holdout") / "report.json")
        assert training["checkpoint_sha256"] == report["checkpoint_sha256"]
        assert seed not in groups[dataset,method]
        groups[dataset,method][seed] = metrics(report)
    assert groups
    datasets={d for d,m in groups}
    methods={m for d,m in groups}
    assert set(groups)=={(d,m) for d in datasets for m in methods}
    for d in datasets:
        source=[{k:v for k,v in r.items() if k.startswith("before_")} for (data,m),rows in groups.items() if d==data for r in rows.values()]
        assert source[0] and all(r==source[0] for r in source)
        groups[d,"No_edit"]={0:{k.replace("before",h):v for k,v in source[0].items() for h in ("fresh","fixed","deployed")}}
    return groups

def main():
    groups=historical()
    datasets={d for d,m in groups}
    columns = [h+"_"+m for h in ("fresh","fixed","deployed") for m in ("ERB","FA","RA")]
    print("dataset method", *columns)
    overall = defaultdict(list)
    for (dataset,method), rows in sorted(groups.items()):
        assert set(rows) == ({0} if method=="No_edit" else {0,1,2})
        rows = list(rows.values())
        overall[method].append(mean(r["fresh_ERB"] for r in rows))
        values = [[r[k] for r in rows] for k in columns]
        print(dataset,method,*(f"{mean(v):.2f}"+(f"±{stdev(v):.2f}" if len(v)>1 else "") for v in values))
    assert all(len(v)==len(datasets) for v in overall.values())
    for method,values in sorted(overall.items()):
        print("mean fresh ERB",method,f"{mean(values):.2f}")
    print("verified edits",sum(len(r) for (_,m),r in groups.items() if m!="No_edit"))
    print("sequential reports",len(list(Path("logs/studies/sequential").glob("*/holdout/report.json"))))

def verify_revision():
    root=Path(__file__).resolve().parent/"review"/"evidence"
    verified=0
    for path in sorted(root.glob("eval/*/*/report.json")):
        r=read(path)
        assert r["partition"]==path.parent.name and r["name"]==path.parents[1].name
        assert r["grid"]==read(root/"source"/r["dataset"]/"check.json")["grid"]
        if "-source-" not in r["name"]:
            assert r["checkpoint_sha256"]==read(root/"models"/r["name"]/"report.json")["checkpoint_sha256"]
        assert set(r["branches"])=={"context","target","predictor"}
        scores=[];drops=[]
        for b in r["branches"].values():
            for h in ["fresh","fixed","deployed","before"]:
                v=b[h];x=100-v["FA"];y=v["RA"]
                assert 0<=x<=100 and 0<=y<=100
                assert abs(v["ERB"]-(2*x*y/(x+y) if x+y else 0))<1e-8
            scores.append(b["fresh"]["ERB"])
            drops.append(b["before"]["RA"]-b["fresh"]["RA"])
        assert abs(mean(scores)-r["score"])<1e-8 and abs(max(drops)-r["drop"])<1e-8
        verified+=1
    print("verified revision evaluations including controls",verified)

if __name__ == "__main__":
    main()
    verify_revision()
