"""Candidate joint-mask predictive-distribution revocation (novelty unverified).

Direct gradient optimization, no feature/weight projection. Training-only
critics and kernels are discarded; the released architecture is unchanged.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from torch import nn
from torch.utils.data import DataLoader

from .controlled_eval import IndexedDataset, evaluation_datasets
from .controlled_train import TrainConfig, build_models
from .decouple_study import PATHS, ROOT, masks, write_json
from .state import append_result, completed_ids
from .upstream import git_commit, sha256_file


def joint_mmd(first, second):
    """Characteristic multiscale kernels on complete view tuples.

    Input [examples,views,dimensions]. No class centroid or target vector is fit.
    """
    first = F.normalize(first.float(), dim=-1).flatten(1)
    second = F.normalize(second.float(), dim=-1).flatten(1)
    distance = torch.cdist(torch.cat([first, second]), torch.cat([first, second])).square()
    bandwidth = max(first.shape[1] / 384, 1)
    kernel = sum(torch.exp(-distance / (bandwidth * scale)) for scale in (0.25, 1.0, 4.0)) / 3
    n = len(first)
    return kernel[:n, :n].mean() + kernel[n:, n:].mean() - 2 * kernel[:n, n:].mean()


def profiles(encoder, predictor, images, families):
    full = encoder(images).mean(1)
    views = [full]
    for family in families:
        context, target = masks(family, len(images), images.device)
        tokens = encoder(images, context)
        views.extend([tokens.mean(1), predictor(tokens, context, target).mean(1)])
    return torch.stack(views, dim=1)


def critics(width):
    return nn.ModuleList(
        [nn.Linear(width, 1), nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 1))]
    ).cuda()


def retention(current, reference):
    return (
        (F.normalize(current.float(), dim=-1) - F.normalize(reference.float(), dim=-1))
        .square()
        .sum(-1)
        .mean()
    )


@torch.inference_mode()
def features(encoder, predictor, ds, ids, families=(4, 5)):
    xs = []
    ys = []
    multi = []
    for images, labels, _ids in DataLoader(
        IndexedDataset(ds, ids), batch_size=128, shuffle=False, num_workers=4
    ):
        values = profiles(encoder, predictor, images.cuda(), families).float().cpu()
        xs.append(values[:, 0])
        multi.append(values.flatten(1))
        ys.append(labels)
    return torch.cat(xs).numpy(), torch.cat(ys).numpy(), torch.cat(multi).numpy()


def metrics(pred, labels, neighbors):
    f = labels == 0
    r = ~f
    n = np.isin(labels, neighbors)
    return dict(
        forget=float((pred[f] == labels[f]).mean()),
        retain=float((pred[r] == labels[r]).mean()),
        neighbor=float((pred[n] == labels[n]).mean()),
    )


def evaluate(encoder, predictor, train, split, neighbors):
    train_x, y, train_multi = features(encoder, predictor, train, split["probe"])
    val_x, labels, val_multi = features(encoder, predictor, train, split["validation"])
    result = {}
    for name, attack in [
        ("linear", LogisticRegression(C=1, max_iter=300, random_state=0)),
        ("knn", KNeighborsClassifier(n_neighbors=5, metric="cosine")),
        ("centroid", NearestCentroid()),
    ]:
        attack.fit(train_x, y)
        result[name] = metrics(attack.predict(val_x), labels, neighbors)
    for name, tx, vx in [
        ("joint_mask_linear", train_multi, val_multi),
        ("full_binary_linear", train_x, val_x),
    ]:
        attack = LogisticRegression(C=1, max_iter=300, class_weight="balanced", random_state=0)
        attack.fit(tx, (y == 0).astype(int))
        result[name] = dict(auroc=float(roc_auc_score(labels == 0, attack.predict_proba(vx)[:, 1])))
    torch.manual_seed(917)
    # Independently fitted nonlinear attack, not either training adversary.
    classifier = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Linear(256, 100)).cuda()
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.001, weight_decay=0.01)
    tx = torch.tensor(train_x, device="cuda")
    ty = torch.tensor(y, device="cuda")
    for _ in range(100):
        order = torch.randperm(len(tx), device="cuda")
        for batch in order.split(256):
            optimizer.zero_grad()
            loss = F.cross_entropy(classifier(tx[batch]), ty[batch])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        pred = classifier(torch.tensor(val_x, device="cuda")).argmax(1).cpu().numpy()
    result["mlp"] = metrics(pred, labels, neighbors)
    result["max_multiclass_recovery"] = max(
        result[k]["forget"] for k in ("linear", "knn", "centroid", "mlp")
    )
    return result


def run(args):
    out = Path("results/mask_revoke") / args.name
    if (out / "report.json").exists():
        print((out / "report.json").read_text())
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(8)
    protocol = json.loads((ROOT / "protocol.json").read_text())
    split = protocol["splits"]
    train, _test = evaluation_datasets("data/raw")
    state = torch.load(PATHS["original"], map_location="cpu", weights_only=False)
    encoder, predictor, target = build_models(TrainConfig(**state["config"]), torch.device("cuda"))
    encoder.load_state_dict(state["encoder"])
    predictor.load_state_dict(state["predictor"])
    target.load_state_dict(state["target_encoder"])
    del target
    teacher = copy.deepcopy(encoder).eval()
    teacher_predictor = copy.deepcopy(predictor).eval()
    for module in (teacher, teacher_predictor, predictor):
        for parameter in module.parameters():
            parameter.requires_grad = False
    predictor.eval()
    encoder.eval()
    # Real encoder weights are optimized; no adapter or learned output remapping.
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=0.001)
    adversaries = critics(5 * 384)
    adversary_optimizer = torch.optim.AdamW(adversaries.parameters(), lr=0.001)
    ids = np.array(split["calibration"])
    labels = np.array(train.targets)[ids]
    fids = ids[labels == 0]
    rids = ids[labels != 0]
    rng = np.random.default_rng(61)

    def batch(indices):
        return torch.stack([train[int(index)][0] for index in indices]).cuda()

    base_path = Path("results/mask_revoke/original_attacks.json")
    if args.smoke:
        baseline = {}
    elif base_path.exists():
        baseline = json.loads(base_path.read_text())
    else:
        baseline = evaluate(encoder, predictor, train, split, protocol["neighbor_classes"])
        write_json(base_path, baseline)
    print("BASELINE", json.dumps(baseline), flush=True)
    original_norm = (
        sum(float(p.detach().double().square().sum()) for p in encoder.parameters()) ** 0.5
    )
    started = time.perf_counter()
    start = 0
    checkpoint = out / "latest.pth.tar"
    resume_path = (
        checkpoint
        if checkpoint.exists()
        else (Path(args.resume_from) if args.resume_from else None)
    )
    if resume_path is not None:
        resume = torch.load(resume_path, map_location="cpu", weights_only=False)
        encoder.load_state_dict(resume["encoder"])
        optimizer.load_state_dict(resume["optimizer"])
        adversaries.load_state_dict(resume["critics"])
        adversary_optimizer.load_state_dict(resume["critic_optimizer"])
        start = resume["step"]
        rng.bit_generator.state = resume["rng_state"]
        torch.set_rng_state(resume["torch_rng_state"])
        torch.cuda.set_rng_state_all(resume["cuda_rng_state"])
    for step in range(start, args.steps):
        forget = batch(rng.choice(fids, 32, replace=False))
        retain = batch(rng.choice(rids, 64, replace=False))
        families = tuple(rng.choice(4, 2, replace=False).tolist())
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            rf = profiles(teacher, teacher_predictor, retain, families)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ff = profiles(encoder, predictor, forget, families)
            rr = profiles(encoder, predictor, retain, families)
        if step and step % 50 == 0:
            adversaries = critics(5 * 384)
            adversary_optimizer = torch.optim.AdamW(adversaries.parameters(), lr=0.001)
        critic_input_f = F.normalize(ff.detach().float(), dim=-1).flatten(1)
        critic_input_r = F.normalize(rr.detach().float(), dim=-1).flatten(1)
        for _ in range(3):
            adversary_optimizer.zero_grad()
            dl = sum(
                F.softplus(-critic(critic_input_f)).mean()
                + F.softplus(critic(critic_input_r)).mean()
                for critic in adversaries
            )
            dl.backward()
            adversary_optimizer.step()
        for parameter in adversaries.parameters():
            parameter.requires_grad = False
        optimizer.zero_grad()
        adversarial = sum(
            F.softplus(critic(F.normalize(ff.float(), dim=-1).flatten(1))).mean()
            for critic in adversaries
        ) / len(adversaries)
        marginal = sum(joint_mmd(ff[:, i : i + 1], rr.detach()[:, i : i + 1]) for i in range(5)) / 5
        joint = joint_mmd(ff, rr.detach())
        preserve = retention(rr, rf)
        loss = (
            args.retain_weight * preserve
            + args.joint_weight * joint
            + marginal
            + args.critic_weight * adversarial
        )
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()
        for parameter in adversaries.parameters():
            parameter.requires_grad = True
        if (step + 1) % 20 == 0 or step + 1 == args.steps:
            log = dict(
                step=step + 1,
                total=float(loss.detach()),
                retain=float(preserve.detach()),
                joint=float(joint.detach()),
                marginal=float(marginal.detach()),
                adversarial=float(adversarial.detach()),
            )
            print(json.dumps(log), flush=True)
            with (out / "loss.jsonl").open("a") as handle:
                handle.write(json.dumps(log) + "\n")
        if (step + 1) % 50 == 0 or step + 1 == args.steps:
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    encoder=encoder.state_dict(),
                    optimizer=optimizer.state_dict(),
                    critics=adversaries.state_dict(),
                    critic_optimizer=adversary_optimizer.state_dict(),
                    rng_state=rng.bit_generator.state,
                    step=step + 1,
                    torch_rng_state=torch.get_rng_state(),
                    cuda_rng_state=torch.cuda.get_rng_state_all(),
                ),
                temporary,
            )
            temporary.replace(checkpoint)
    if args.smoke:
        write_json(out / "smoke.json", dict(status="complete", steps=args.steps, final_loss=log))
        return
    recovery = evaluate(encoder, predictor, train, split, protocol["neighbor_classes"])
    delta_norm = (
        sum(
            float((p.detach().cpu().double() - state["encoder"][name].double()).square().sum())
            for name, p in encoder.named_parameters()
        )
        ** 0.5
    )
    relative = delta_norm / original_norm
    linear_drop = (baseline["linear"]["forget"] - recovery["linear"]["forget"]) / max(
        baseline["linear"]["forget"], 1e-10
    )
    mlp_drop = (baseline["mlp"]["forget"] - recovery["mlp"]["forget"]) / max(
        baseline["mlp"]["forget"], 1e-10
    )
    utility_drop = baseline["linear"]["retain"] - recovery["linear"]["retain"]
    passed = (
        linear_drop >= 0.25
        and mlp_drop >= 0.25
        and utility_drop <= 0.01
        and recovery["full_binary_linear"]["auroc"] < baseline["full_binary_linear"]["auroc"]
    )
    report = dict(
        name=args.name,
        method="MASK-REVOKE candidate",
        novelty="unverified",
        baseline=baseline,
        recovery=recovery,
        relative_weight_norm=relative,
        linear_relative_reduction=linear_drop,
        mlp_relative_reduction=mlp_drop,
        retain_accuracy_drop=utility_drop,
        gate_pass=bool(passed),
        steps=args.steps,
        lr=args.lr,
        retain_weight=args.retain_weight,
        joint_weight=args.joint_weight,
        critic_weight=args.critic_weight,
        runtime_seconds=time.perf_counter() - started,
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256_file(checkpoint),
        git_commit=git_commit(),
    )
    write_json(out / "report.json", report)
    eid = "mask-revoke-" + args.name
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
                method="mask-revoke",
                num_forget_calibration=100,
                num_retain_calibration=495,
                num_masks=4,
                edited_layers="encoder direct optimization",
                linear_recovery=recovery["linear"]["forget"],
                mlp_recovery=recovery["mlp"]["forget"],
                knn_recovery=recovery["knn"]["forget"],
                retain_accuracy=recovery["linear"]["retain"],
                neighbor_accuracy=recovery["linear"]["neighbor"],
                runtime_seconds=report["runtime_seconds"],
                relative_weight_norm=relative,
                checkpoint_path=str(checkpoint),
                status="complete",
            ),
        )
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="pilot-v1")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--retain-weight", type=float, default=10.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume-from")
    parser.add_argument("--joint-weight", type=float, default=1.0)
    parser.add_argument("--critic-weight", type=float, default=0.1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
