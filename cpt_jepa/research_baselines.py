"""Preliminary supervised-head baseline ports for the controlled JEPA encoder.

SCRUB follows the paper's teacher/student KL objective with an explicitly stated
200 max/min alternating + 200 retain-only schedule. This is not a claim of the
authors' original backbone/data/hyperparameter reproduction.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import nn

from .controlled_eval import evaluation_datasets
from .controlled_train import TrainConfig, build_models
from .decouple_study import PATHS, ROOT, write_json
from .mask_revoke import evaluate, features
from .state import append_result, completed_ids
from .upstream import git_commit, sha256_file


def teacher_kl(student, teacher, temperature=4.0):
    return (
        F.kl_div(
            F.log_softmax(student / temperature, dim=1),
            F.softmax(teacher / temperature, dim=1),
            reduction="batchmean",
        )
        * temperature**2
    )


def run(method,args):
    out = Path("results/mask_revoke") / (args.name or ("baseline-" + method))
    if (out / "report.json").exists():
        print((out / "report.json").read_text())
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    source_commit=git_commit()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    split = protocol["splits"]
    ds, _ = evaluation_datasets("data/raw")
    source = torch.load(PATHS["original"], map_location="cpu", weights_only=False)
    encoder, predictor, target = build_models(TrainConfig(**source["config"]), torch.device("cuda"))
    del target
    encoder.load_state_dict(source["encoder"])
    predictor.load_state_dict(source["predictor"])
    encoder.eval()
    predictor.eval()
    for parameter in predictor.parameters():
        parameter.requires_grad = False
    tx, ty, _multi = features(encoder, predictor, ds, split["probe"])
    classifier = LogisticRegression(C=1, max_iter=300, random_state=0).fit(tx, ty)
    head = nn.Linear(384, 100).cuda()
    with torch.no_grad():
        head.weight.copy_(torch.tensor(classifier.coef_, device="cuda"))
        head.bias.copy_(torch.tensor(classifier.intercept_, device="cuda"))
    teacher_head=copy.deepcopy(head).eval()
    for parameter in teacher_head.parameters():parameter.requires_grad=False
    # Preserve the initial fixed-head study; standard classifier adaptation can
    # instead optimize the auxiliary supervised head and discard it at release.
    for parameter in head.parameters():
        parameter.requires_grad = args.train_head
    teacher = copy.deepcopy(encoder).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    parameters=list(encoder.parameters())+(list(head.parameters()) if args.train_head else [])
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.001)
    ids = np.array(split["calibration"])
    labels = np.array(ds.targets)[ids]
    fi = ids[labels == 0]
    ri = ids[labels != 0]
    if args.expanded:
        excluded=set(split['validation']+split['anchors']+split['probe'])
        fi=np.array([i for i,c in enumerate(ds.targets) if c==0 and i not in excluded])
        ri=np.array([i for i,c in enumerate(ds.targets) if c!=0 and i not in excluded])
    rng = np.random.default_rng(61+args.seed)

    def batch(indices):
        items = [ds[int(index)] for index in indices]
        images=torch.stack([item[0] for item in items]).cuda()
        if args.augment:
            images=torch.where(torch.rand(len(images),1,1,1,device='cuda')>.5,images.flip(-1),images)
            images=images*torch.empty(len(images),1,1,1,device='cuda').uniform_(.9,1.1)
            padded=F.pad(images,(4,4,4,4),mode='reflect');offsets=rng.integers(0,9,size=(len(images),2))
            images=torch.stack([padded[i,:,int(a):int(a)+32,int(b):int(b)+32] for i,(a,b) in enumerate(offsets)])
        return images,torch.tensor([item[1] for item in items],device='cuda')

    started = time.perf_counter()
    latest=out/'latest.pth.tar';start=0;elapsed_before=0.
    if latest.exists():
        resumed=torch.load(latest,map_location='cpu',weights_only=False)
        encoder.load_state_dict(resumed['encoder']);optimizer.load_state_dict(resumed['optimizer'])
        if args.train_head:head.load_state_dict(resumed['head'])
        rng.bit_generator.state=resumed['rng'];torch.set_rng_state(resumed['torch_rng']);torch.cuda.set_rng_state_all(resumed['cuda_rng'])
        start=resumed['step'];elapsed_before=resumed['elapsed']
    for step in range(start,args.steps):
        if method == "gradient_ascent" or (
            method == "scrub_paper_port" and step < args.steps//2 and step % 2 == 0
        ):
            images, y = batch(rng.choice(fi, 32, replace=False))
            logits = head(encoder(images).mean(1))
            if method == "gradient_ascent":
                loss = -F.cross_entropy(logits, y)
            else:
                with torch.no_grad():
                    teacher_logits = teacher_head(teacher(images).mean(1))
                loss = -teacher_kl(logits, teacher_logits)
        else:
            images, y = batch(rng.choice(ri, 64, replace=False))
            logits = head(encoder(images).mean(1))
            loss = F.cross_entropy(logits, y)
            if method == "scrub_paper_port":
                with torch.no_grad():
                    teacher_logits = teacher_head(teacher(images).mean(1))
                loss = loss + teacher_kl(logits, teacher_logits)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if (step+1)%250==0:
            temporary=latest.with_suffix('.tmp')
            torch.save(dict(encoder=encoder.state_dict(),head=head.state_dict(),optimizer=optimizer.state_dict(),step=step+1,rng=rng.bit_generator.state,
                            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),elapsed=elapsed_before+time.perf_counter()-started),temporary)
            temporary.replace(latest)
    recovery = evaluate(encoder, predictor, ds, split, protocol["neighbor_classes"])
    relative = (
        sum(
            float((p.detach().cpu().double() - source["encoder"][name].double()).square().sum())
            for name, p in encoder.named_parameters()
        )
        / sum(float(p.detach().double().square().sum()) for p in teacher.parameters())
    ) ** 0.5
    checkpoint = out / "edited.pth.tar"
    torch.save(
        dict(
            encoder=encoder.state_dict(),
            method=method,
            source_sha256=sha256_file(PATHS["original"]),
        ),
        checkpoint,
    )
    report = dict(
        method=method,
        recovery=recovery,
        steps=args.steps,
        lr=args.lr,
        expanded=args.expanded,
        train_head=args.train_head,
        seed=args.seed,
        source_commit=source_commit,
        relative_weight_norm=relative,
        runtime_seconds=elapsed_before+time.perf_counter() - started,
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256_file(checkpoint),
        protocol=f"{args.steps} encoder AdamW updates; supervised auxiliary head trainable={args.train_head}; expanded={args.expanded}; augment={args.augment}; update-matched, not FLOP-matched",
        adaptation="SCRUB paper-equation port with explicit schedule; not original-author benchmark reproduction"
        if method == "scrub_paper_port"
        else "standard objective",
    )
    write_json(out / "report.json", report)
    eid = args.name or ("baseline-" + method + "-class0-seed0")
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
                method=method,
                num_forget_calibration=len(fi),
                num_retain_calibration=len(ri),
                edited_layers="image encoder",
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method", choices=["retain_ft", "gradient_ascent", "scrub_paper_port"], required=True
    )
    parser.add_argument('--name');parser.add_argument('--steps',type=int,default=400)
    parser.add_argument('--lr',type=float,default=1e-5);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--expanded',action='store_true')
    parser.add_argument('--augment',action='store_true')
    parser.add_argument('--train-head',action='store_true',help='Optimize the auxiliary supervised classifier as in classifier-based methods; release/evaluate encoder only')
    args=parser.parse_args()
    run(args.method,args)
