"""Resumable controlled DECOUPLE diagnostics and bounded validation gate."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

from .controlled_eval import IndexedDataset, evaluation_datasets, resolve_module
from .controlled_train import TrainConfig, build_models
from .decouple import (
    compile_moments,
    consensus,
    cosine,
    coupling,
    cov,
    invsqrt,
    overlap,
    shrink,
    spectrum,
)
from .state import append_result, completed_ids
from .upstream import git_commit, sha256_file

ROOT = Path("results/decouple")
LAYERS = [f"blocks.{i}.{kind}" for i in (3, 7, 11) for kind in ("attn.proj", "mlp.fc2")]
PATHS = {
    name: f"artifacts/checkpoints/controlled-jepa-vicreg-global-{suffix}/latest.pth.tar"
    for name, suffix in [("original", "original-seed0"), ("retrain", "oracle-without-class0-seed0")]
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def masks(family, batch, device):
    rng = np.random.default_rng(821 + family)
    order = rng.permutation(64)
    return (
        torch.tensor(order[:40], device=device).expand(batch, -1),
        torch.tensor(order[40:56], device=device).expand(batch, -1),
    )


def model(name):
    state = torch.load(PATHS[name], map_location="cpu", weights_only=False)
    encoder, predictor, target = build_models(TrainConfig(**state["config"]), torch.device("cuda"))
    encoder.load_state_dict(state["encoder"])
    target.load_state_dict(state["target_encoder"])
    encoder.eval()
    target.eval()
    del predictor, state
    return encoder, target


def protocol():
    train, test = evaluation_datasets("data/raw")
    rng = np.random.default_rng(2041)
    split = {key: [] for key in ("calibration", "validation", "anchors", "probe")}
    labels = np.asarray(train.targets)
    for cls in range(100):
        ids = np.flatnonzero(labels == cls)
        rng.shuffle(ids)
        counts = (100, 100, 0, 50) if cls == 0 else (5, 5, 5, 50)
        offset = 0
        for key, count in zip(split, counts, strict=True):
            split[key].extend(ids[offset : offset + count].tolist())
            offset += count
    sets = [set(ids) for ids in split.values()]
    assert all(not sets[i] & sets[j] for i in range(len(sets)) for j in range(i))
    with open("data/raw/cifar-100-python/train", "rb") as f:
        metadata = pickle.load(f, encoding="bytes")
    fine = np.array(metadata[b"fine_labels"])
    coarse = np.array(metadata[b"coarse_labels"])
    neighbor_classes = sorted(set(fine[coarse == coarse[fine == 0][0]].tolist()) - {0})
    test_ids = []
    for cls in range(100):
        test_ids.extend(
            np.flatnonzero(np.array(test.targets) == cls)[: 10 if cls else 100].tolist()
        )
    split["test"] = test_ids
    result = dict(
        seed=2041,
        splits=split,
        neighbor_classes=neighbor_classes,
        calibration_masks=list(range(4)),
        unseen_masks=list(range(4, 8)),
        projected_dimension=64,
        shrinkage=0.1,
        selected_layers=2,
        rank_grid=[2, 4, 8],
        rho_grid=[0.0003, 0.001, 0.003],
        proceed_thresholds=dict(
            relative_recovery_reduction=0.10,
            max_retain_drop=0.03,
            relative_spectrum_distance_reduction=0.10,
        ),
        selection="validation only; require >=10% recovery and spectrum-distance improvement, retain drop <=3pp; choose smallest norm then largest recovery reduction",
        caveat="Original CIFAR test was already used during CPT development; DECOUPLE validation is disjoint from calibration/probe/anchors, final test is confirmatory on previously exposed data.",
    )
    write_json(ROOT / "protocol.json", result)
    return train, test, result


@torch.inference_mode()
def cache(name, split, ds, ids, encoder, target, qh, qz, families=range(8)):
    path = ROOT / "cache" / f"{name}-{split}.npz"
    if path.exists():
        return dict(np.load(path))
    loader = DataLoader(IndexedDataset(ds, ids), batch_size=128, shuffle=False, num_workers=4)
    collected = {key: [] for key in ["z", "embedding", "labels"] + LAYERS}
    captured = {}
    handles = []
    for layer in LAYERS:

        def hook(_module, inputs, _output, key=layer):
            captured[key] = inputs[0].mean(1).float().cpu().numpy()

        handles.append(resolve_module(encoder, layer).register_forward_hook(hook))
    from src.masks.utils import apply_masks

    try:
        for family in families:
            temporary = {key: [] for key in ["z"] + LAYERS}
            for images, labels, _indices in loader:
                images = images.cuda()
                cx, tg = masks(family, len(images), images.device)
                encoder(images, cx)
                for layer in LAYERS:
                    temporary[layer].append(captured[layer])
                z = target(images)
                z = F.layer_norm(z, (z.shape[-1],))
                z = apply_masks(z, [tg]).mean(1).float().cpu().numpy() @ qz
                temporary["z"].append(z)
            for key in temporary:
                collected[key].append(np.concatenate(temporary[key]))
        for images, labels, _indices in loader:
            collected["embedding"].append(encoder(images.cuda()).mean(1).float().cpu().numpy())
            collected["labels"].append(labels.numpy())
    finally:
        for handle in handles:
            handle.remove()
    result = {
        key: np.stack(value) if key in ["z"] + LAYERS else np.concatenate(value)
        for key, value in collected.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    return result


def project(x, q):
    return x @ q


def diagnostic(original, retrain, anchors, retrain_anchors, qh):
    rows = []
    summaries = {}
    rng = np.random.default_rng(81)
    y = original["labels"]
    fi = y == 0
    ri = y != 0
    neighbors = np.isin(y, json.loads((ROOT / "protocol.json").read_text())["neighbor_classes"])
    for layer in LAYERS:
        h = project(original[layer], qh[layer])
        ho = project(retrain[layer], qh[layer])
        z = original["z"]
        ha = project(anchors[layer], qh[layer]).reshape(-1, 64)
        oa = project(retrain_anchors[layer], qh[layer]).reshape(-1, 64)
        # Alignment uses independent retained anchors, never forget examples.
        rotation = la.orthogonal_procrustes(oa - oa.mean(0), ha - ha.mean(0))[0]
        ho = (ho - oa.mean(0)) @ rotation + ha.mean(0)
        alignment_error = float(la.norm(ho[:, ri] - h[:, ri]) / la.norm(h[:, ri]))
        hpool = h[:4, ri].reshape(-1, 64)
        zpool = z[:4, ri].reshape(-1, 64)
        lh = invsqrt(shrink(cov(hpool)))
        lz = invsqrt(shrink(cov(zpool)))
        ef = []
        oracle_change = []
        permutations = []
        for m in range(8):
            cr = coupling(h[m, ri], z[m, ri], lh, lz)
            cf = coupling(h[m, fi], z[m, fi], lh, lz)
            coracle = coupling(ho[m, fi], z[m, fi], lh, lz)
            ef.append(cf - cr)
            oracle_change.append(cf - coracle)
        for comparison in ("retain", "neighbors", "matched"):
            es = []
            for m in range(4):
                if comparison == "neighbors":
                    reference = neighbors
                elif comparison == "matched":
                    retain_ids = np.flatnonzero(ri)
                    distances = ((h[m, fi][:, None, :] - h[m, ri][None, :, :]) ** 2).sum(-1)
                    selected = np.unique(np.argsort(distances, axis=1)[:, :3])
                    reference = retain_ids[selected]
                else:
                    reference = ri
                es.append(
                    coupling(h[m, fi], z[m, fi], lh, lz)
                    - coupling(h[m, reference], z[m, reference], lh, lz)
                )
            excess = np.mean(es, axis=0)
            change = np.mean(oracle_change[:4], axis=0)
            # Shuffle class assignment, preserving H-Z pairs; random-class control shares sample count.
            for _ in range(32):
                ids = rng.permutation(len(y))
                pf = ids[: fi.sum()]
                pr = ids[fi.sum() :]
                pe = np.mean(
                    [
                        coupling(h[m, pf], z[m, pf], lh, lz) - coupling(h[m, pr], z[m, pr], lh, lz)
                        for m in range(4)
                    ],
                    axis=0,
                )
                permutations.append(cosine(pe, change))
            u, s, vt = la.svd(excess, full_matrices=False)
            ud, _, vtd = la.svd(change, full_matrices=False)
            for k in (1, 2, 4, 8, 16):
                us, vs, cons = consensus(es, k)
                unseen_u = []
                unseen_v = []
                for e in ef[4:]:
                    um, _, vm = la.svd(e, full_matrices=False)
                    unseen_u.append(overlap(us, um[:, :k]))
                    unseen_v.append(overlap(vs, vm.T[:, :k]))
                rows.append(
                    dict(
                        layer=layer,
                        comparison=comparison,
                        rank=k,
                        alignment=cosine(excess, change),
                        permutation_mean=float(np.mean(permutations[-32:])),
                        permutation_p=float(
                            (1 + np.sum(np.array(permutations[-32:]) >= cosine(excess, change)))
                            / 33
                        ),
                        random_class_alignment=float(np.mean(permutations[-16:])),
                        h_oracle_overlap=overlap(u[:, :k], ud[:, :k]),
                        z_oracle_overlap=overlap(vt.T[:, :k], vtd.T[:, :k]),
                        h_oracle_angle=float(
                            np.degrees(la.subspace_angles(u[:, :k], ud[:, :k])).mean()
                        ),
                        z_oracle_angle=float(
                            np.degrees(la.subspace_angles(vt.T[:, :k], vtd.T[:, :k])).mean()
                        ),
                        seen_h_overlap=cons["h_overlap"],
                        seen_z_overlap=cons["z_overlap"],
                        unseen_h_overlap=float(np.mean(unseen_u)),
                        unseen_z_overlap=float(np.mean(unseen_v)),
                        joint_h_overlap=cons["joint_h_overlap"],
                        joint_z_overlap=cons["joint_z_overlap"],
                        oracle_coordinate_alignment_error=alignment_error,
                        singular_value=float(s[k - 1]),
                        effective_rank=float(
                            np.exp(-np.sum((s / s.sum()) * np.log(s / s.sum() + 1e-30)))
                        ),
                        random_subspace_overlap=k / 64,
                    )
                )
            if comparison == "retain":
                us, vs, cons = consensus(es, 8)
                magnitude = la.norm(excess)
                specificity = magnitude / max(
                    la.norm(
                        np.mean([coupling(h[m, ri], z[m, ri], lh, lz) for m in range(4)], axis=0)
                    ),
                    1e-10,
                )
                conditioning = np.linalg.cond(shrink(cov(hpool)))
                score = (
                    magnitude
                    * specificity
                    * np.sqrt(cons["h_overlap"] * cons["z_overlap"])
                    / np.sqrt(conditioning)
                )
                summaries[layer] = dict(
                    score=float(score),
                    magnitude=float(magnitude),
                    specificity=float(specificity),
                    conditioning=float(conditioning),
                    mask_consensus=cons,
                    alignment=cosine(excess, change),
                )
                np.savez(
                    ROOT / "cache" / f"consensus-{layer}.npz", excess=np.stack(es), lh=lh, lz=lz
                )
    write_csv("results/decouple_oracle_alignment.csv", rows)
    write_json(ROOT / "layer_scores.json", summaries)
    return rows, summaries


def probe(train_x, labels, test_x, test_labels, neighbors):
    classifier = LogisticRegression(C=1, max_iter=300, random_state=0)
    classifier.fit(train_x, labels)
    pred = classifier.predict(test_x)
    f = test_labels == 0
    r = ~f
    n = np.isin(test_labels, neighbors)
    return dict(
        forget=float(np.mean(pred[f] == test_labels[f])),
        retain=float(np.mean(pred[r] == test_labels[r])),
        neighbor=float(np.mean(pred[n] == test_labels[n])),
    )


@torch.inference_mode()
def edited_features(encoder, ds, ids, layer, qh, qz, target, families):
    # Only cache selected layer to avoid saving large tensors for every configuration.
    loader = DataLoader(IndexedDataset(ds, ids), batch_size=128, shuffle=False, num_workers=4)
    embeddings = []
    labels = []
    hs = []
    zs = []
    current = []

    def hook(_module, inputs, _output):
        current.append(inputs[0].mean(1).float().cpu().numpy() @ qh[layer])

    handle = resolve_module(encoder, layer).register_forward_hook(hook)
    from src.masks.utils import apply_masks

    try:
        for family in families:
            hmask = []
            zmask = []
            for images, label, _indices in loader:
                images = images.cuda()
                cx, tg = masks(family, len(images), images.device)
                encoder(images, cx)
                hmask.append(current.pop())
                z = target(images)
                z = F.layer_norm(z, (z.shape[-1],))
                zmask.append(apply_masks(z, [tg]).mean(1).float().cpu().numpy() @ qz)
            hs.append(np.concatenate(hmask))
            zs.append(np.concatenate(zmask))
        for images, label, _indices in loader:
            embeddings.append(encoder(images.cuda()).mean(1).float().cpu().numpy())
            current.clear()
            labels.append(label.numpy())
    finally:
        handle.remove()
    return dict(
        embedding=np.concatenate(embeddings),
        labels=np.concatenate(labels),
        h=np.stack(hs),
        z=np.stack(zs),
    )


def dependence(h, z, labels):
    result = {}
    for name, keep in [("forget", labels == 0), ("retain", labels != 0)]:
        specs = [spectrum(h[m, keep], z[m, keep]) for m in range(len(h))]
        result[name] = dict(
            spectrum=np.mean([s["values"] for s in specs], axis=0).tolist(),
            top=float(np.mean([s["top"] for s in specs])),
            top8_sum=float(np.mean([s["top8_sum"] for s in specs])),
            squared_energy=float(np.mean([s["squared_energy"] for s in specs])),
            cross_covariance_norm=float(np.mean([s["cross_covariance_norm"] for s in specs])),
        )
    return result


def cheap_gate(train, test, p, original, oracle, calibration, qh, qz, scores):
    encoder, target = model("original")
    oracle_encoder, _unused = model("retrain")
    # Freeze the same original target encoder for all three models.
    probe_ids = p["splits"]["probe"]
    val_ids = p["splits"]["validation"]

    def full_features(enc, ds, ids):
        values = []
        labels = []
        with torch.inference_mode():
            for images, label, _index in DataLoader(
                IndexedDataset(ds, ids), batch_size=128, num_workers=4
            ):
                values.append(enc(images.cuda()).mean(1).cpu().numpy())
                labels.append(label.numpy())
        return np.concatenate(values), np.concatenate(labels)

    ox, py = full_features(encoder, train, probe_ids)
    rx, _ = full_features(oracle_encoder, train, probe_ids)
    baseline = probe(ox, py, original["embedding"], original["labels"], p["neighbor_classes"])
    retrain_probe = probe(rx, py, oracle["embedding"], oracle["labels"], p["neighbor_classes"])
    # Refit consensus on calibration only; diagnostic validation directions
    # never enter the weight compiler.
    calibration_scores = {}
    fi = calibration["labels"] == 0
    ri = ~fi
    for layer in LAYERS:
        h = calibration[layer] @ qh[layer]
        z = calibration["z"]
        lh = invsqrt(shrink(cov(h[:4, ri].reshape(-1, 64))))
        lz = invsqrt(shrink(cov(z[:4, ri].reshape(-1, 64))))
        excess = [
            coupling(h[m, fi], z[m, fi], lh, lz) - coupling(h[m, ri], z[m, ri], lh, lz)
            for m in range(4)
        ]
        _, _, cs = consensus(excess, 8)
        magnitude = la.norm(np.mean(excess, axis=0))
        retain_norm = la.norm(
            np.mean([coupling(h[m, ri], z[m, ri], lh, lz) for m in range(4)], axis=0)
        )
        condition = np.linalg.cond(shrink(cov(h[:4, ri].reshape(-1, 64))))
        calibration_scores[layer] = float(
            magnitude**2
            / max(retain_norm, 1e-10)
            * np.sqrt(cs["h_overlap"] * cs["z_overlap"])
            / np.sqrt(condition)
        )
        np.savez(
            ROOT / "cache" / f"calibration-consensus-{layer}.npz",
            excess=np.stack(excess),
            lh=lh,
            lz=lz,
        )
    chosen = sorted(calibration_scores, key=calibration_scores.get, reverse=True)[:2]
    write_json(ROOT / "calibration_oracle_free_scores.json", calibration_scores)
    write_json(
        ROOT / "selected_layers.json", dict(layers=chosen, selection="oracle-free score only")
    )
    rows = []
    details = {}
    norm_full = 0.0
    for param in encoder.parameters():
        norm_full += float(param.detach().double().square().sum())
    for layer in chosen:
        module = resolve_module(encoder, layer)
        w = module.weight.detach().cpu().numpy().copy()
        saved = np.load(ROOT / "cache" / f"calibration-consensus-{layer}.npz")
        cf = calibration["labels"] == 0
        cr = ~cf
        hf = calibration[layer][:4, cf].reshape(-1, w.shape[1])
        hr = calibration[layer][:4, cr].reshape(-1, w.shape[1])
        zf = calibration["z"][:4, cf].reshape(-1, 64)
        zr = calibration["z"][:4, cr].reshape(-1, 64)
        original_dep = dependence(
            original[layer][4:] @ qh[layer], original["z"][4:], original["labels"]
        )
        oracle_dep = dependence(oracle[layer][4:] @ qh[layer], oracle["z"][4:], oracle["labels"])
        base_distance = float(
            la.norm(np.array(original_dep["forget"]["spectrum"]) - oracle_dep["forget"]["spectrum"])
        )
        for k in (2, 4, 8):
            u, v, cs = consensus(saved["excess"], k)
            vh = original[layer] @ qh[layer]
            vz = original["z"]
            vf = original["labels"] == 0
            vr = ~vf
            unseen_h = []
            unseen_z = []
            for m in range(4, 8):
                e = coupling(vh[m, vf], vz[m, vf], saved["lh"], saved["lz"]) - coupling(
                    vh[m, vr], vz[m, vr], saved["lh"], saved["lz"]
                )
                eu, _, evt = la.svd(e, full_matrices=False)
                unseen_h.append(overlap(u, eu[:, :k]))
                unseen_z.append(overlap(v, evt.T[:, :k]))
            unseen_h = float(np.mean(unseen_h))
            unseen_z = float(np.mean(unseen_z))
            if min(cs["h_overlap"], cs["z_overlap"], unseen_h, unseen_z) < 0.5:
                write_json(
                    ROOT / "rejected" / f"{layer}-k{k}.json",
                    dict(
                        reason="mask consensus below 0.5; no edit compiled",
                        seen=cs,
                        unseen_h=unseen_h,
                        unseen_z=unseen_z,
                    ),
                )
                continue
            # Map retain-whitened target channels back to raw projected Z coordinates.
            target_channels = saved["lz"] @ v
            for rho in (0.0003, 0.001, 0.003):
                eid = f"decouple-val-class0-seed0-{layer}-k{k}-rho{rho}"
                receipt = ROOT / "runs" / f"{eid}.json"
                if receipt.exists():
                    report = json.loads(receipt.read_text())
                    rows.append(report["row"])
                    details[eid] = report
                    continue
                started = time.perf_counter()
                delta, solve = compile_moments(w, hf, zf, hr, zr, target_channels, rho)
                with torch.no_grad():
                    module.weight.copy_(
                        torch.tensor(w + delta, device="cuda", dtype=module.weight.dtype)
                    )
                # Candidate-layer input H cannot respond to edits of W itself;
                # measure its output Y for the gate, with the same fixed projection.
                output_projection = qh[layer] if module.out_features == qh[layer].shape[0] else qz
                yorig = original[layer][4:] @ w.T @ output_projection
                yoracle = (
                    oracle[layer][4:]
                    @ resolve_module(oracle_encoder, layer).weight.detach().cpu().numpy().T
                    @ output_projection
                )
                od = dependence(yorig, original["z"][4:], original["labels"])
                rd = dependence(yoracle, oracle["z"][4:], oracle["labels"])
                base_distance = float(
                    la.norm(np.array(od["forget"]["spectrum"]) - rd["forget"]["spectrum"])
                )
                changed = edited_features(
                    encoder, train, val_ids, layer, qh, qz, target, range(4, 8)
                )
                ex, _ = full_features(encoder, train, probe_ids)
                recovery = probe(
                    ex, py, changed["embedding"], changed["labels"], p["neighbor_classes"]
                )
                # Native H is unchanged at this edited layer, so exact Y moments
                # follow from cached H and the merged W, including mean centering.
                dy = dependence(
                    original[layer][4:] @ (w + delta).T @ output_projection,
                    original["z"][4:],
                    original["labels"],
                )
                distance = float(
                    la.norm(np.array(dy["forget"]["spectrum"]) - rd["forget"]["spectrum"])
                )
                relative_recovery = (baseline["forget"] - recovery["forget"]) / max(
                    baseline["forget"], 1e-10
                )
                distance_gain = (base_distance - distance) / max(base_distance, 1e-10)
                passed = (
                    relative_recovery >= 0.1
                    and distance_gain >= 0.1
                    and baseline["retain"] - recovery["retain"] <= 0.03
                    and cs["h_overlap"] >= 0.5
                    and cs["z_overlap"] >= 0.5
                )
                row = dict(
                    experiment_id=eid,
                    layer=layer,
                    rank=k,
                    rho=rho,
                    original_recovery=baseline["forget"],
                    decouple_recovery=recovery["forget"],
                    retrain_recovery=retrain_probe["forget"],
                    original_retain=baseline["retain"],
                    retain_accuracy=recovery["retain"],
                    neighbor_accuracy=recovery["neighbor"],
                    relative_recovery_reduction=relative_recovery,
                    baseline_retrain_spectrum_distance=base_distance,
                    retrain_spectrum_distance=distance,
                    relative_spectrum_distance_reduction=distance_gain,
                    unconstrained_norm=solve["unconstrained_norm"],
                    applied_norm=solve["applied_norm"],
                    full_model_norm=float(la.norm(delta) / np.sqrt(norm_full)),
                    seen_h_consistency=cs["h_overlap"],
                    seen_z_consistency=cs["z_overlap"],
                    unseen_h_consistency=unseen_h,
                    unseen_z_consistency=unseen_z,
                    runtime_seconds=time.perf_counter() - started,
                    gate_pass=bool(passed),
                )
                report = dict(
                    row=row,
                    solve=solve,
                    original_dependency=od,
                    retrain_dependency=rd,
                    decouple_dependency=dy,
                    input_dependency_reference=dict(original=original_dep, retrain=oracle_dep),
                )
                write_json(receipt, report)
                rows.append(row)
                details[eid] = report
                if eid not in completed_ids("RESULTS.csv"):
                    append_result(
                        "RESULTS.csv",
                        dict(
                            experiment_id=eid,
                            git_commit=git_commit(),
                            dataset="cifar100-validation",
                            model="vit_small-jepa-vicreg",
                            checkpoint_hash=sha256_file(PATHS["original"]),
                            forget_target=0,
                            seed=0,
                            method="decouple-jepa",
                            num_forget_calibration=100,
                            num_retain_calibration=495,
                            num_masks=4,
                            **{"lambda": 10.0, "gamma": 0.001},
                            edited_layers=layer,
                            rank=k,
                            linear_recovery=recovery["forget"],
                            retain_accuracy=recovery["retain"],
                            neighbor_accuracy=recovery["neighbor"],
                            relative_weight_norm=row["full_model_norm"],
                            runtime_seconds=row["runtime_seconds"],
                            status="complete",
                        ),
                    )
                with torch.no_grad():
                    module.weight.copy_(torch.tensor(w, device="cuda"))
                print(json.dumps(row), flush=True)
    write_csv(ROOT / "cheap_gate.csv", rows)
    return rows, details


def figures(alignment, gate):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for comparison in ("retain", "neighbors", "matched"):
        subset = [r for r in alignment if r["comparison"] == comparison and r["rank"] == 8]
        axes[0].plot(range(len(subset)), [r["alignment"] for r in subset], "o-", label=comparison)
    axes[0].set_xticks(
        range(6), [x.replace("blocks.", "") for x in LAYERS], rotation=45, ha="right"
    )
    axes[0].set_ylabel("Excess / oracle-change cosine")
    axes[0].legend()
    for layer in LAYERS:
        subset = [r for r in alignment if r["comparison"] == "retain" and r["layer"] == layer]
        axes[1].plot(
            [r["rank"] for r in subset],
            [r["unseen_z_overlap"] for r in subset],
            "o-",
            label=layer.replace("blocks.", ""),
        )
    axes[1].set_xlabel("Rank")
    axes[1].set_ylabel("Unseen target subspace overlap")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(ROOT / "oracle_alignment_and_masks.pdf")
    fig.savefig(ROOT / "oracle_alignment_and_masks.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for layer in LAYERS:
        subset = [r for r in alignment if r["comparison"] == "retain" and r["layer"] == layer]
        for ax, side in zip(axes, ("h", "z"), strict=True):
            ax.plot(
                [r["rank"] for r in subset],
                [r[f"{side}_oracle_overlap"] for r in subset],
                "o-",
                label=layer.replace("blocks.", ""),
            )
            ax.set_xlabel("Rank")
            ax.set_ylabel(f"{side.upper()} excess/oracle subspace overlap")
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(ROOT / "oracle_alignment_by_rank.pdf")
    fig.savefig(ROOT / "oracle_alignment_by_rank.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    for layer in sorted(set(r["layer"] for r in gate)):
        subset = [r for r in gate if r["layer"] == layer]
        ax.scatter(
            [r["applied_norm"] for r in subset],
            [r["relative_recovery_reduction"] for r in subset],
            label=layer,
        )
    ax.axhline(0.1, color="black", linestyle="--", label="Required recovery reduction")
    ax.set_xscale("log")
    ax.set_xlabel("Relative layer update norm")
    ax.set_ylabel("Relative fresh recovery reduction")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "cheap_gate.pdf")
    fig.savefig(ROOT / "cheap_gate.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["cache", "diagnostic", "gate", "all", "figures"], default="all"
    )
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.stage == "figures":

        def numeric_rows(path):
            records = list(csv.DictReader(open(path)))
            for record in records:
                for key, value in record.items():
                    try:
                        record[key] = float(value)
                    except ValueError:
                        pass
            return records

        figures(
            numeric_rows("results/decouple_oracle_alignment.csv"),
            numeric_rows(ROOT / "cheap_gate.csv"),
        )
        return
    torch.set_num_threads(8)
    torch.manual_seed(0)
    train, test, p = protocol()
    rng = np.random.default_rng(91)
    qh = {
        layer: la.qr(rng.normal(size=(1536 if "mlp" in layer else 384, 64)), mode="economic")[
            0
        ].astype("float32")
        for layer in LAYERS
    }
    qz = la.qr(rng.normal(size=(384, 64)), mode="economic")[0].astype("float32")
    encoder, target = model("original")
    for name in ("original", "retrain"):
        if name == "retrain":
            del encoder
            torch.cuda.empty_cache()
            encoder, _other_target = model("retrain")
            del _other_target
        for split in ("calibration", "validation", "anchors"):
            cache(name, split, train, p["splits"][split], encoder, target, qh, qz)
    del encoder, target
    torch.cuda.empty_cache()

    def read(name, split):
        return dict(np.load(ROOT / "cache" / f"{name}-{split}.npz"))

    original = read("original", "validation")
    oracle = read("retrain", "validation")
    alignment, scores = diagnostic(
        original, oracle, read("original", "anchors"), read("retrain", "anchors"), qh
    )
    if args.stage in ("cache", "diagnostic"):
        return
    rows, _details = cheap_gate(
        train, test, p, original, oracle, read("original", "calibration"), qh, qz, scores
    )
    figures(alignment, rows)
    write_json(
        ROOT / "stage_receipt.json",
        dict(
            status="complete",
            candidate_count=len(rows),
            promising=sum(r["gate_pass"] for r in rows),
            completed_commit=git_commit(),
            test_evaluated=False,
            weight_files_emitted=False,
            decision="MODIFY" if not any(r["gate_pass"] for r in rows) else "PENDING_CONTROLS",
        ),
    )


if __name__ == "__main__":
    main()
