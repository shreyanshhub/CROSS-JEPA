"""Recompute Table 1 from the held-out readouts with the Python standard library."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from compare import read, metrics

def main():
    base = Path("logs/whole_classification")
    groups = defaultdict(dict)
    for path in sorted(base.glob("*-holdout/report.json")):
        if not path.parent.name.endswith("mainv2-holdout") and "-rank-s" not in path.parent.name:
            continue
        report = read(path)
        assert report["partition"] == "holdout"
        assert set(report["readouts"]) == {"target", "context", "predictor"}
        dataset, method, seed = (report[k] for k in ("dataset","method","seed"))
        group = "v2" if "-rank-s" in path.parent.name else "whole_baselines"
        training = read(Path("logs") / group / path.parent.name.removesuffix("-holdout") / "report.json")
        assert training["checkpoint_sha256"] == report["checkpoint_sha256"]
        assert seed not in groups[dataset,method]
        groups[dataset,method][seed] = metrics(report)
    assert len(groups) == 24
    columns = [h+"_"+m for h in ("fresh","deployed") for m in ("ERB","FA","RA")]
    print("dataset method", *columns)
    overall = defaultdict(list)
    for (dataset,method), rows in sorted(groups.items()):
        assert set(rows) == {0,1,2}
        rows = list(rows.values())
        overall[method].append(mean(r["fresh_ERB"] for r in rows))
        values = [[r[k] for r in rows] for k in columns]
        print(dataset,method,*(f"{mean(v):.2f}±{stdev(v):.2f}" for v in values))
    assert len(overall)==8 and all(len(v)==3 for v in overall.values())
    for method,values in sorted(overall.items()):
        print("mean fresh ERB",method,f"{mean(values):.2f}")
    assert round(mean(overall["SCORE_JEPA_v2_rank"]),2)==64.39
    assert len(list(Path("logs/studies/sequential").glob("*/holdout/report.json"))) == 30

if __name__ == "__main__":
    main()
