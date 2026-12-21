"""Cross-fitted, differentiable retraining attacks for JEPA unlearning.

The attack is refitted by a small kernel-ridge solve on each support batch.
Encoder gradients pass through this solve and the disjoint query risk. There
is no feature projection, fixed adversary, or per-example replacement target.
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

from .controlled_eval import evaluation_datasets
from .controlled_train import TrainConfig, build_models
from .decouple_study import PATHS, ROOT, write_json
from .mask_revoke import evaluate, profiles, retention
from .state import append_result, completed_ids
from .upstream import git_commit, sha256_file


def kernel(x, y, kind, bandwidth=1.0):
    if kind=='rbf_raw':
        return torch.exp(-bandwidth*torch.cdist(x.float(),y.float()).square()/x.shape[-1])
    x = F.normalize(x.float(), dim=-1)
    y = F.normalize(y.float(), dim=-1)
    if kind == "linear":
        return x @ y.T
    distance = torch.cdist(x, y).square()
    return sum(torch.exp(-distance / scale) for scale in (0.125, 0.5, 2.0)) / 3


def deep_profiles(encoder,predictor,images,families):
    collected={};handles=[]
    for index in (3,7):
        def hook(_module,_inputs,output,key=index):collected[key]=output.mean(1)
        handles.append(encoder.blocks[index].register_forward_hook(hook))
    try:
        full=encoder(images).mean(1)
        layers=[collected[3],collected[7]]
    finally:
        for handle in handles:handle.remove()
    views=[full]+layers
    from .decouple_study import masks
    for family in families:
        context,target=masks(family,len(images),images.device)
        tokens=encoder(images,context)
        views.extend([tokens.mean(1),predictor(tokens,context,target).mean(1)])
    return torch.stack(views,dim=1)


def fit_predict(support, labels, query, kind="rbf", ridge=0.1, standardized=False, bandwidth=1.0):
    """Fit intercept-bearing kernel ridge; differentiate through adaptation."""
    if standardized:
        mean=support.float().mean(0,keepdim=True)
        scale=support.float().std(0,unbiased=False,keepdim=True).clamp_min(.01)
        support=(support-mean)/scale;query=(query-mean)/scale
    k = kernel(support, support, kind, bandwidth)
    q = kernel(query, support, kind, bandwidth)
    # A constant kernel supplies an intercept without centering away its gradient.
    k = k + 1.0
    q = q + 1.0
    positive=labels.flatten()>0
    weights=torch.where(positive,len(labels)/(2*positive.sum()),len(labels)/(2*(~positive).sum()))
    coefficients = torch.linalg.solve(k+torch.diag(ridge/weights),labels.float())
    return q @ coefficients


def rank_independence(scores,num_positive=None):
    scores=scores.flatten()
    standardized=(scores-scores.mean())/scores.std(unbiased=False).clamp_min(1e-5)
    half=len(scores)//2 if num_positive is None else num_positive
    if not 0<half<len(scores):raise ValueError('Both query classes are required')
    soft_auc=torch.sigmoid((standardized[:half,None]-standardized[None,half:])/.5).mean()
    return 4*(soft_auc-.5).square()


def recovery_risk(support, labels, query, rank_risk=False,standardized=False,hard_attacks=False,wide_attacks=False,detach_support=False,ignore_predictive=False,single_views=None,num_positive_query=None):
    # Compare a full-image decoder, a nonlinear full-image decoder, and a joint
    # mask/predictor decoder. Query labels are deliberately not used as targets:
    # both reversed and correct separability must be erased, rather than flipped.
    terms = []
    has_depth=support.shape[1]>5
    if ignore_predictive:
        if not has_depth:raise ValueError('Predictive-profile ablation requires full/depth profiles')
        support=support[:,:3];query=query[:,:3]
    if detach_support:
        support=support.detach()
    choices=[(0, "linear"), (0, "rbf"), (None, "rbf")]
    if has_depth:choices.extend([(1,'linear'),(1,'rbf'),(2,'linear'),(2,'rbf')])
    if hard_attacks:choices.extend([(0,'rbf_raw'),(1,'rbf_raw'),(2,'rbf_raw'),(None,'rbf_raw')])
    if single_views is not None:
        choices=[(v,kind) for v in single_views for kind in (('linear','rbf','rbf_raw') if hard_attacks else ('linear','rbf'))]
        choices.extend([(None,kind) for kind in (('rbf','rbf_raw') if hard_attacks else ('rbf',))])
    for view, kind in choices:
        sx = support.flatten(1) if view is None else support[:, view]
        qx = query.flatten(1) if view is None else query[:, view]
        for ridge in ((.001,.01,.1) if hard_attacks else (.1,)):
            for bandwidth in ((.5,1.,2.) if wide_attacks and kind=='rbf_raw' else (1.,)):
                prediction=fit_predict(sx, labels, qx, kind,ridge=ridge,standardized=standardized,bandwidth=bandwidth)
                terms.append(rank_independence(prediction,num_positive_query) if rank_risk else prediction.square().mean())
    risks=torch.stack(terms)
    if hard_attacks:return .1*torch.logsumexp(risks/.1,dim=0)-.1*np.log(len(terms))
    return risks.mean()


def run(args):
    root = Path("results/recovery_game")
    out = root / args.name
    if (out / "report.json").exists():
        print((out / "report.json").read_text())
        return
    out.mkdir(parents=True, exist_ok=True)
    source_commit = git_commit()
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(105 + args.seed)
    protocol = json.loads((ROOT / "protocol.json").read_text())
    split = protocol["splits"]
    ds, _ = evaluation_datasets("data/raw")
    source = torch.load(PATHS["original"], map_location="cpu", weights_only=False)
    encoder, predictor, target = build_models(TrainConfig(**source["config"]), torch.device("cuda"))
    del target
    encoder.load_state_dict(source["encoder"])
    predictor.load_state_dict(source["predictor"])
    teacher = copy.deepcopy(encoder).eval()
    encoder.eval()
    predictor.eval()
    for module in (teacher, predictor):
        for p in module.parameters():
            p.requires_grad = False
    teacher_predictor = copy.deepcopy(predictor)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=0.001)
    ids = np.array(split["calibration"])
    labels = np.array(ds.targets)[ids]
    fi = ids[labels == 0]
    ri = ids[labels != 0]
    # An optional richer calibration split uses only previously unused training
    # images, never probe/validation/anchor/test images.
    if args.expanded:
        excluded = set(split["validation"] + split["anchors"] + split["probe"])
        fi = np.array([i for i, c in enumerate(ds.targets) if c == 0 and i not in excluded])
        ri = np.array([i for i, c in enumerate(ds.targets) if c != 0 and i not in excluded])

    def batch(indices):
        images = torch.stack([ds[int(i)][0] for i in indices]).cuda()
        if args.augment:
            # Per-image spatial/color variation broadens the calibrated image
            # support; the teacher sees precisely the same retained image views.
            flips = torch.rand(len(images), 1, 1, 1, device="cuda") > 0.5
            images = torch.where(flips, images.flip(-1), images)
            images = images * torch.empty(len(images), 1, 1, 1, device="cuda").uniform_(0.9, 1.1)
            padded=F.pad(images,(4,4,4,4),mode='reflect')
            offsets=rng.integers(0,9,size=(len(images),2))
            images=torch.stack([padded[i,:,int(a):int(a)+32,int(b):int(b)+32] for i,(a,b) in enumerate(offsets)])
        return images

    base = json.loads(Path("results/mask_revoke/original_attacks.json").read_text())
    checkpoint = out / "latest.pth.tar"
    start = 0
    resume_path = (
        checkpoint
        if checkpoint.exists()
        else (Path(args.resume_from) if args.resume_from else None)
    )
    if resume_path:
        resumed = torch.load(resume_path, map_location="cpu", weights_only=False)
        encoder.load_state_dict(resumed["encoder"])
        optimizer.load_state_dict(resumed["optimizer"])
        start = resumed["step"]
        rng.bit_generator.state = resumed["numpy_rng"]
        torch.set_rng_state(resumed["torch_rng"])
        torch.cuda.set_rng_state_all(resumed["cuda_rng"])
    started = time.perf_counter()
    start_step=start
    parent_hash=sha256_file(resume_path) if resume_path else None
    torch.cuda.reset_peak_memory_stats()
    norm = sum(float(p.detach().double().square().sum()) for p in teacher.parameters()) ** 0.5
    profile_fn=deep_profiles if args.deep else profiles
    for step in range(start, args.steps):
        sf,sr=(64,512) if args.wide_attacks else ((64,256) if args.hard_attacks else (32,32))
        nf,nr=sf+32,sr+32
        f = rng.choice(fi, nf, replace=False)
        r = rng.choice(ri, nr, replace=False)
        assert not set(f[:sf]) & set(f[sf:])
        assert not set(r[:sr]) & set(r[sr:])
        family = tuple(rng.choice(4, 2, replace=False).tolist())
        images = batch(np.concatenate([f, r]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values = profile_fn(encoder, predictor, images, family)
            with torch.no_grad():
                reference = profile_fn(teacher, teacher_predictor, images[nf:], family)
        support = torch.cat([values[:sf], values[nf:nf+sr]])
        query = torch.cat([values[sf:nf], values[nf+sr:]])
        attack_labels = torch.cat(
            [torch.ones(sf, 1, device="cuda"), -torch.ones(sr, 1, device="cuda")]
        )
        if args.permuted_labels:
            attack_labels=attack_labels[torch.as_tensor(rng.permutation(len(attack_labels)),device='cuda')]
        unlearn = recovery_risk(support, attack_labels, query,args.rank_risk,args.standardized,args.hard_attacks,args.wide_attacks,args.detach_support,args.ignore_predictive)
        retain = retention(values[nf:], reference)
        loss = unlearn + args.retain_weight * retain
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 25 == 0 or step + 1 == args.steps:
            record = dict(
                step=step + 1,
                recovery_risk=float(unlearn.detach()),
                retain_loss=float(retain.detach()),
                loss=float(loss.detach()),
            )
            print(json.dumps(record), flush=True)
            with (out / "loss.jsonl").open("a") as h:
                h.write(json.dumps(record) + "\n")
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    encoder=encoder.state_dict(),
                    optimizer=optimizer.state_dict(),
                    step=step + 1,
                    numpy_rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all(),
                ),
                temporary,
            )
            temporary.replace(checkpoint)
    if args.smoke:
        write_json(out / "smoke.json", dict(status="complete", steps=args.steps,
                   runtime_seconds=time.perf_counter()-started,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20))
        return
    recovery = evaluate(encoder, predictor, ds, split, protocol["neighbor_classes"])
    delta = (
        sum(
            float((p.detach().cpu().double() - source["encoder"][name].double()).square().sum())
            for name, p in encoder.named_parameters()
        )
        ** 0.5
        / norm
    )
    maximum = max(recovery[k]["forget"] for k in ("linear", "mlp", "knn", "centroid"))
    # The stricter attack-complete screen prevents one weak decoder from deciding
    # success. Passing it triggers separate unseen-mask and fine-tuning attacks.
    passed = (
        all(
            recovery[k]["forget"] <= 0.75 * base[k]["forget"]
            for k in ("linear", "mlp", "knn", "centroid")
        )
        and base["linear"]["retain"] - recovery["linear"]["retain"] <= 0.01
        and recovery["full_binary_linear"]["auroc"] <= 0.75
        and recovery["joint_mask_linear"]["auroc"] <= 0.75
    )
    result = dict(
        name=args.name,
        source_commit=source_commit,
        steps=args.steps,
        lr=args.lr,
        retain_weight=args.retain_weight,
        seed=args.seed,
        rank_risk=args.rank_risk,
        deep=args.deep,
        standardized=args.standardized,
        hard_attacks=args.hard_attacks,
        wide_attacks=args.wide_attacks,
        detach_support=args.detach_support,
        permuted_labels=args.permuted_labels,
        ignore_predictive=args.ignore_predictive,
        expanded=args.expanded,
        augment=args.augment,
        num_forget=len(fi),
        num_retain=len(ri),
        baseline=base,
        recovery=recovery,
        relative_weight_norm=delta,
        gate_pass=bool(passed),
        maximum_recovery=maximum,
        runtime_seconds=time.perf_counter() - started,
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256_file(checkpoint),
        resume_from=str(resume_path) if resume_path else None,
        parent_checkpoint_sha256=parent_hash,
        start_step=start_step,
        peak_vram_mb=torch.cuda.max_memory_allocated()/2**20,
        novelty="unverified",
    )
    write_json(out / "report.json", result)
    eid = "recovery-game-" + args.name
    if eid not in completed_ids("RESULTS.csv"):
        append_result(
            "RESULTS.csv",
            dict(
                experiment_id=eid,
                git_commit=source_commit,
                dataset="cifar100-validation",
                model="vit_small-jepa-vicreg",
                checkpoint_hash=sha256_file(PATHS["original"]),
                forget_target=0,
                seed=args.seed,
                method="cross-fitted-recovery-game",
                num_forget_calibration=len(fi),
                num_retain_calibration=len(ri),
                num_masks=4,
                edited_layers="native image encoder",
                linear_recovery=recovery["linear"]["forget"],
                mlp_recovery=recovery["mlp"]["forget"],
                knn_recovery=recovery["knn"]["forget"],
                retain_accuracy=recovery["linear"]["retain"],
                neighbor_accuracy=recovery["linear"]["neighbor"],
                runtime_seconds=result["runtime_seconds"],
                relative_weight_norm=delta,
                checkpoint_path=str(checkpoint),
                status="complete",
            ),
        )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="pilot-v1")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--retain-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rank-risk",action='store_true')
    parser.add_argument("--deep",action='store_true')
    parser.add_argument("--standardized",action='store_true')
    parser.add_argument("--hard-attacks",action='store_true')
    parser.add_argument("--wide-attacks",action='store_true',help='64F/512R support and standardized RBF bandwidth multipliers .5/1/2; requires --hard-attacks')
    parser.add_argument('--detach-support',action='store_true',help='Mechanism ablation: refit attacks on detached support features')
    parser.add_argument('--permuted-labels',action='store_true',help='Negative control: permute support labels in each episode')
    parser.add_argument('--ignore-predictive',action='store_true',help='Ablate masked/predictor recovery risk while retaining ALL teacher-retention profiles and encoder forwards')
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--resume-from")
    arguments=parser.parse_args()
    if arguments.wide_attacks and not arguments.hard_attacks:
        parser.error('--wide-attacks requires --hard-attacks')
    if arguments.ignore_predictive and not arguments.deep:parser.error('--ignore-predictive requires --deep')
    run(arguments)
