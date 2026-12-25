"""Audit all study receipts and reproduce statistical tables. Run from repository root."""

import csv, json, random, math, itertools
from pathlib import Path
from collections import defaultdict
import numpy as np

root = Path("evidence/runs")
out = Path("evidence/statistics")
out.mkdir(exist_ok=True)


def read(p):
    return json.loads(Path(p).read_text())


plan = read("review/plan.json")
ds = list(plan["classes"])
methods = ["source"] + plan["methods"]
variants = "same rho0 rho1 linear uniform nommd noloo nomargin noce frozen".split()
times = ["0", "5", "10", "25", "100"]


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            lineterminator="\n",
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
        )
        w.writeheader()
        w.writerows(rows)


def avg(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def sd(rows):
    return (
        {k: float(np.std([r[k] for r in rows], ddof=1)) for k in rows[0]}
        if len(rows) > 1
        else {}
    )


def metrics(r):
    assert set(r["branches"]) == {"context", "target", "predictor"}
    a = {}
    for b, z in r["branches"].items():
        for h in ["fresh", "fixed", "deployed", "before"]:
            if h not in z:
                continue
            x, y = 100 - z[h]["FA"], z[h]["RA"]
            assert (
                0 <= x <= 100
                and 0 <= y <= 100
                and np.isclose(z[h]["ERB"], 2 * x * y / (x + y) if x + y else 0)
            )
            for k, v in z[h].items():
                a[b + "_" + h + "_" + k] = v
    for k in list(a):
        if k.startswith("context_"):
            a[k[8:]] = np.mean([a[b + k[7:]] for b in r["branches"]])
    if "fidelity" in r:
        for g, z in r["fidelity"].items():
            a.update({g + "_" + k: v for k, v in z.items()})
        a["transfer"] = r["retained_predictor"]["accuracy"]
        for g, z in r.get("object", {}).items():
            for k in ["FA", "RA", "ERB"]:
                a[g + "_" + k] = z[k]
    return a


def load(d, m, c, s, i, v):
    n = f"{d}-{m}-c{c}-s{s}-i{i}-{v}"
    p = "validation" if v == "full" else "holdout"
    r = read(root / "eval" / n / p / "report.json")
    assert (r["name"], r["partition"], r["dataset"], r["request"]) == (n, p, d, c)
    assert r["grid"] == read("review/evidence/source/" + d + "/check.json")["grid"]
    a = metrics(r)
    assert np.isclose(a["fresh_ERB"], r["score"]) and np.isclose(
        max(b["before"]["RA"] - b["fresh"]["RA"] for b in r["branches"].values()),
        r["drop"],
    )
    if m != "source":
        t = read(root / "models" / n / "report.json")
        assert t["checkpoint_sha256"] == r["checkpoint_sha256"]
        assert t["steps"] == plan["steps"][i % 3] and t["lr"] == plan["lr"][i // 3]
        if m == "cross":
            assert t["variant"] == v or v == "locked"
    if v == "full":
        return r
    if v == "locked" and c == 0 and m != "source":
        w = read(root / "attacks" / n / "weights/report.json")
        z = read(root / "attacks" / n / "nonlinear/report.json")
        assert (
            w["initial_checkpoint_sha256"]
            == z["checkpoint_sha256"]
            == r["checkpoint_sha256"]
        )
        assert set(times) == set(w["curve"])
        assert w["shots_per_class"] == 50
        assert not set(w["positive_probe_ids"] + w["negative_probe_ids"]).intersection(
            w["holdout_ids"]
        )
        ids = (w["positive_probe_ids"], w["negative_probe_ids"], w["holdout_ids"])
        assert attack_ids.setdefault((d, s), ids) == ids
        for b in z["attacks"]:
            a[b + "_mlp"] = z["attacks"][b]["auroc"]
            for j in times:
                a[b + "_u" + j] = w["curve"][j][b]["auroc"]
        a["seconds"] = t.get("optimization_runtime_seconds", t.get("runtime_seconds"))
        a["MiB"] = t["peak_vram_mb"]
    return a


def paired(x, draw):
    x = np.asarray(x)
    ci = np.percentile(x[draw].mean(1), [2.5, 97.5])
    signs = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    return dict(
        delta=x.mean(),
        low=ci[0],
        high=ci[1],
        wins=int((x > 0).sum()),
        p=np.mean(abs(signs @ x) >= abs(x.sum()) - 1e-9),
    )


def holm(rows):
    p = 0
    for j, r in enumerate(sorted(rows, key=lambda z: z["p"])):
        p = max(p, min(1, (len(rows) - j) * r["p"]))
        r["holm"] = p


attack_ids = {}
main = {}
spread = {}
extra = {}
comp = {}
ab = defaultdict(list)
locked = {}
gates = {}
selection = []
seedrows = []
classrows = []
pair = []
ablrows = []
comprows = []
grid = []


def draws(n):
    return np.random.default_rng(plan["bootstrap_seed"]).integers(
        n, size=(plan["replicates"], n)
    )


rng = random.Random(plan["draw_seed"])
for d, K in zip(ds, [200, 101, 397]):
    labels = plan["classes"][d]
    classes = list(map(int, list(labels)[1:]))
    assert classes == rng.sample(range(1, K), 10)
    for m in methods:
        i = 0
        if m not in ["source", "leace"]:
            rr = [load(d, m, 0, 0, i, "full") for i in range(9)]
            valid = [j for j, r in enumerate(rr) if r["drop"] <= plan["max_drop_pp"]]
            i = min(valid, key=lambda j: (-rr[j]["score"], j % 3, j // 3), default=None)
            gates[d, m] = min(r["drop"] for r in rr)
            for j, r in enumerate(rr):
                grid.append(
                    dict(
                        dataset=d,
                        method=m,
                        index=j,
                        lr=plan["lr"][j // 3],
                        steps=plan["steps"][j % 3],
                        ERB=r["score"],
                        drop=r["drop"],
                        selected=i == j,
                    )
                )
            selection.append(
                dict(
                    dataset=d,
                    method=m,
                    eligible=len(valid),
                    minimum_drop=gates[d, m],
                    index=i,
                )
            )
            if i is None:
                continue
        locked[d, m] = i
        if m == "leace":
            a = metrics(read(root / "leace" / d / "report.json"))
            a["joint_mlp"] = read(root / "leace" / d / "nonlinear/report.json")[
                "attacks"
            ]["joint"]["auroc"]
            rows = [a]
        else:
            rows = [
                load(d, m, 0, s, i, "locked")
                for s in ([0] if m == "source" else plan["original_seeds"])
            ]
        main[d, m] = avg(rows)
        spread[d, m] = sd(rows)
        seedrows.extend(
            dict(dataset=d, method=m, seed=j, **r) for j, r in enumerate(rows)
        )
        if m in plan["methods"][:5]:
            E = [load(d, m, c, 0, i, "locked") for c in classes]
            extra[d, m] = E
            classrows.extend(
                dict(dataset=d, method=m, request=c, label=labels[str(c)], **r)
                for c, r in zip(classes, E)
            )
    for m in plan["methods"][:4]:
        if (d, m) not in extra:
            continue
        pair.append(
            dict(
                dataset=d,
                method=m,
                **paired(
                    [
                        x["fresh_ERB"] - y["fresh_ERB"]
                        for x, y in zip(extra[d, "cross"], extra[d, m])
                    ],
                    draws(10),
                ),
            )
        )
    for v in ["context", "predictor", "target", "locked"]:
        a = load(d, "cross", 0, 0, locked[d, "cross"], v)
        comp[d, v] = a
        comprows.append(dict(dataset=d, variant=v, **a))
    for c in classes[:3]:
        for v in ["locked"] + variants:
            a = load(d, "cross", c, 0, locked[d, "cross"], v)
            ab[v].append(a)
            ablrows.append(dict(dataset=d, request=c, variant=v, **a))
holm(pair)
diff = []
for v in variants:
    x = [a["fresh_ERB"] - b["fresh_ERB"] for a, b in zip(ab["locked"], ab[v])]
    idx = np.concatenate(
        [
            np.random.default_rng(829).integers(3, size=(20000, 3, 3))[:, :, j] + 3 * j
            for j in range(3)
        ],
        axis=1,
    )
    diff.append(dict(variant=v, **paired(x, idx)))
holm(diff)
for n, rows in [
    ("grid", grid),
    ("selection", selection),
    ("seeds", seedrows),
    ("classes", classrows),
    ("paired", pair),
    ("ablations", ablrows),
    ("ablation_effects", diff),
    ("components", comprows),
    ("means", [dict(dataset=d, method=m, **r) for (d, m), r in main.items()]),
    ("sd", [dict(dataset=d, method=m, **r) for (d, m), r in spread.items() if r]),
]:
    save(n, rows)
expected = (
    len(grid)
    + len(seedrows)
    - len(ds)
    + len(classrows)
    + len(ablrows)
    - len(ab["locked"])
    + len(comprows)
    - len(ds)
)
assert expected == len(list(root.glob("eval/*/*/report.json")))
print(
    "Verified",
    len(grid),
    "validation reports,",
    len(seedrows) - 2 * len(ds),
    "edits with attacks,",
    len(classrows),
    "class evaluations",
)
sensitivity = []
for p in sorted(root.glob("sensitivity/*/report.json")):
    r = read(p)
    sensitivity.append(
        dict(dataset=r["dataset"], method=r["method"], seed=r["seed"], **metrics(r))
    )
save("sensitivity", sensitivity)
save(
    "class_summary",
    [
        dict(
            dataset=d,
            method=m,
            **{
                k + "_" + q: v
                for q, fun in [("mean", avg), ("sd", sd)]
                for k, v in fun(a).items()
            },
        )
        for (d, m), a in extra.items()
    ],
)
save(
    "recovery",
    [
        dict(
            dataset=r["dataset"],
            method=r["method"],
            seed=r["seed"],
            **{k: v for k, v in r.items() if "_mlp" in k or "_u" in k},
        )
        for r in seedrows
        if "joint_mlp" in r
    ],
)
save(
    "ablation_summary",
    [
        dict(
            variant=v,
            **{
                k + "_" + q: x
                for q, fun in [("mean", avg), ("sd", sd)]
                for k, x in fun(a).items()
            },
        )
        for v, a in ab.items()
    ],
)
