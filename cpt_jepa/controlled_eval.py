"""One-class controlled CPT-JEPA central-hypothesis gate.

This is deliberately a single, predeclared operating point. It uses training
images only for edit/probe fitting and the official CIFAR-100 test split once
for evaluation. Broader sweeps remain blocked until this gate is understood.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .cache import assert_disjoint_ids, deterministic_masks
from .closed_form import compile_linear_edit, merge_edit
from .controlled_train import TrainConfig, build_models, seed_everything
from .metrics import relative_weight_norm
from .state import append_result, completed_ids
from .transport import (
    barycentric_targets,
    conditional_cost,
    diagnostics,
    donor_plan,
    mask_conditioned_plan,
)
from .upstream import git_commit, sha256_file


class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, indices: list[int]):
        self.base = base
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = self.indices[item]
        image, label = self.base[index]
        return image, label, index


def evaluation_datasets(root: str):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    train = datasets.CIFAR100(root, train=True, download=True, transform=transform)
    test = datasets.CIFAR100(root, train=False, download=True, transform=transform)
    return train, test


def stratified_indices(targets: list[int], per_class: int, seed: int, excluded: set[int] | None = None) -> list[int]:
    generator = np.random.default_rng(seed)
    excluded = excluded or set()
    selected = []
    labels = np.asarray(targets)
    for class_id in sorted(set(targets)):
        candidates = np.flatnonzero(labels == class_id)
        candidates = np.asarray([index for index in candidates if int(index) not in excluded])
        generator.shuffle(candidates)
        selected.extend(int(index) for index in candidates[:per_class])
    return selected


def select_calibration(targets: list[int], forget_class: int, n_forget: int, retain_per_class: int, seed: int):
    generator = np.random.default_rng(seed)
    labels = np.asarray(targets)
    forget = np.flatnonzero(labels == forget_class)
    generator.shuffle(forget)
    forget = [int(index) for index in forget[:n_forget]]
    retain = []
    for class_id in sorted(set(targets)):
        if class_id == forget_class:
            continue
        candidates = np.flatnonzero(labels == class_id)
        generator.shuffle(candidates)
        retain.extend(int(index) for index in candidates[:retain_per_class])
    return forget, retain


def resolve_module(model: torch.nn.Module, dotted_name: str) -> torch.nn.Module:
    module = model
    for part in dotted_name.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


@torch.inference_mode()
def collect_masked(
    encoder: torch.nn.Module,
    module: torch.nn.Module,
    dataset: Dataset,
    indices: list[int],
    num_masks: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    contexts, inputs, outputs, keys = [], [], [], []
    captured_inputs: list[torch.Tensor] = []
    captured_outputs: list[torch.Tensor] = []

    def hook(_module, hook_inputs, hook_output):
        captured_inputs.append(hook_inputs[0].detach().cpu())
        captured_outputs.append(hook_output.detach().cpu())

    handle = module.register_forward_hook(hook)
    loader = DataLoader(IndexedDataset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=4)
    try:
        for mask_id in range(num_masks):
            for images, _labels, image_indices in loader:
                masks = []
                for image_index in image_indices.tolist():
                    spec = deterministic_masks(str(image_index), encoder.patch_embed.num_patches, num_masks, 0.625, seed)[mask_id]
                    masks.append(spec["context"])
                    keys.append((int(image_index), mask_id))
                mask_tensor = torch.tensor(masks, dtype=torch.long, device=device)
                images = images.to(device, non_blocking=True)
                representation = encoder(images, mask_tensor)
                contexts.append(representation.mean(dim=1).cpu())
                inputs.append(captured_inputs.pop())
                outputs.append(captured_outputs.pop())
    finally:
        handle.remove()
    return torch.cat(contexts), torch.cat(inputs), torch.cat(outputs), keys


@torch.inference_mode()
def extract_embeddings(encoder, dataset: Dataset, indices: list[int], batch_size: int, device: torch.device):
    loader = DataLoader(IndexedDataset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=4)
    embeddings, labels = [], []
    for images, batch_labels, _indices in loader:
        representation = encoder(images.to(device, non_blocking=True))
        embeddings.append(representation.mean(dim=1).float().cpu().numpy())
        labels.append(batch_labels.numpy())
    return np.concatenate(embeddings), np.concatenate(labels)


@torch.inference_mode()
def collect_predictive(
    encoder,
    target_encoder,
    predictor,
    dataset: Dataset,
    indices: list[int],
    num_masks: int,
    batch_size: int,
    seed: int,
    target_patches: int,
    device: torch.device,
):
    """Collect context means, target tokens, and predictor outputs on unseen masks."""
    from src.masks.utils import apply_masks

    contexts, targets, predictions = [], [], []
    loader = DataLoader(
        IndexedDataset(dataset, indices), batch_size=batch_size,
        shuffle=False, num_workers=4,
    )
    for mask_id in range(num_masks):
        for images, _labels, image_indices in loader:
            context_masks, target_masks = [], []
            for image_index in image_indices.tolist():
                spec = deterministic_masks(
                    str(image_index), encoder.patch_embed.num_patches,
                    num_masks, 0.625, seed,
                )[mask_id]
                context_masks.append(spec["context"])
                target_masks.append(spec["target"][:target_patches])
            context_mask = torch.tensor(context_masks, dtype=torch.long, device=device)
            target_mask = torch.tensor(target_masks, dtype=torch.long, device=device)
            images = images.to(device, non_blocking=True)
            context = encoder(images, context_mask)
            prediction = predictor(context, context_mask, target_mask)
            target = target_encoder(images)
            target = F.layer_norm(target, (target.shape[-1],))
            target = apply_masks(target, [target_mask])
            contexts.append(context.mean(dim=1).float().cpu())
            targets.append(target.float().cpu())
            predictions.append(prediction.float().cpu())
    return torch.cat(contexts), torch.cat(targets), torch.cat(predictions)


def predictive_similarity(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(F.cosine_similarity(prediction.flatten(1), target.flatten(1), dim=1).mean())


def probe_metrics(train_x, train_y, test_x, test_y, forget_class: int) -> dict[str, float]:
    probe = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", random_state=0)
    probe.fit(train_x, train_y)
    prediction = probe.predict(test_x)
    forget = test_y == forget_class
    return {
        "accuracy": float((prediction == test_y).mean()),
        "forget_accuracy": float((prediction[forget] == test_y[forget]).mean()),
        "retain_accuracy": float((prediction[~forget] == test_y[~forget]).mean()),
    }


def run(args) -> dict[str, object]:
    if args.experiment_id and args.experiment_id in completed_ids(args.results):
        return {"experiment_id": args.experiment_id, "status": "skipped_complete"}
    seed_everything(args.seed)
    device = torch.device("cuda")
    checkpoint_path = Path(args.checkpoint)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    train_config = TrainConfig(**state["config"])
    encoder, predictor, target_encoder = build_models(train_config, device)
    encoder.load_state_dict(state["encoder"])
    predictor.load_state_dict(state["predictor"])
    target_encoder.load_state_dict(state["target_encoder"])
    encoder.eval()
    predictor.eval()
    target_encoder.eval()
    train_set, test_set = evaluation_datasets(args.data_root)
    forget_indices, retain_indices = select_calibration(
        train_set.targets, args.forget_class, args.num_forget, args.retain_per_class, args.seed,
    )
    probe_indices = stratified_indices(
        train_set.targets, args.probe_per_class, args.seed + 1,
        excluded=set(forget_indices + retain_indices),
    )
    test_indices = list(range(len(test_set)))
    assert_disjoint_ids(
        [f"train:{index}" for index in forget_indices],
        [f"train:{index}" for index in retain_indices],
        [f"train:{index}" for index in probe_indices],
        [f"test:{index}" for index in test_indices],
    )
    module = resolve_module(encoder, args.layer)
    if not isinstance(module, torch.nn.Linear):
        raise TypeError(f"candidate module is not linear: {args.layer}")
    started = time.perf_counter()
    forget_context, forget_inputs, _forget_outputs, forget_keys = collect_masked(
        encoder, module, train_set, forget_indices, args.num_masks, args.batch_size,
        args.seed, device,
    )
    retain_context, retain_inputs, retain_outputs, retain_keys = collect_masked(
        encoder, module, train_set, retain_indices, args.num_masks, args.batch_size,
        args.seed, device,
    )
    cost = conditional_cost(forget_context, retain_context)
    if args.no_mask_conditioning:
        plan = donor_plan(cost, method="sinkhorn", tau=args.tau, top_k=args.top_k)
    else:
        plan = mask_conditioned_plan(
            cost,
            torch.tensor([mask_id for _image_id, mask_id in forget_keys]),
            torch.tensor([mask_id for _image_id, mask_id in retain_keys]),
            method="sinkhorn", tau=args.tau, top_k=args.top_k,
        )
    counterfactual_outputs = barycentric_targets(
        plan, retain_outputs.flatten(1),
    ).reshape(forget_inputs.shape[0], forget_inputs.shape[1], module.out_features)
    hf = forget_inputs.reshape(-1, forget_inputs.shape[-1]).T
    y_cf = counterfactual_outputs.reshape(-1, counterfactual_outputs.shape[-1]).T
    hr_all = retain_inputs.reshape(-1, retain_inputs.shape[-1])
    if len(hr_all) > args.max_retain_tokens:
        selection = torch.randperm(len(hr_all), generator=torch.Generator().manual_seed(args.seed))[:args.max_retain_tokens]
        hr_all = hr_all[selection]
    solution = compile_linear_edit(
        module.weight.detach().cpu(), hf, y_cf, hr_all.T,
        bias=None if module.bias is None else module.bias.detach().cpu(),
        retain_lambda=args.retain_lambda, ridge_gamma=args.ridge_gamma,
        rank=args.rank, edit_bias=False,
    )
    original_weight = module.weight.detach().clone()
    merged_weight, _ = merge_edit(module.weight.detach().cpu(), solution)
    forget_test_indices = [
        index for index, label in enumerate(test_set.targets)
        if label == args.forget_class
    ][:args.num_forget]
    retain_test_indices = stratified_indices(test_set.targets, 1, args.seed + 2)
    retain_test_indices = [
        index for index in retain_test_indices
        if test_set.targets[index] != args.forget_class
    ]
    probe_train_original, probe_labels = extract_embeddings(
        encoder, train_set, probe_indices, args.batch_size, device,
    )
    test_original, test_labels = extract_embeddings(
        encoder, test_set, test_indices, args.batch_size, device,
    )
    original_forget_context, original_forget_target, original_forget_prediction = collect_predictive(
        encoder, target_encoder, predictor, test_set, forget_test_indices,
        args.unseen_masks, args.batch_size, args.seed + 10_000,
        train_config.target_patches, device,
    )
    donor_context, donor_target, _donor_prediction = collect_predictive(
        encoder, target_encoder, predictor, train_set, retain_indices,
        args.unseen_masks, args.batch_size, args.seed + 10_000,
        train_config.target_patches, device,
    )
    _retain_context, retain_original_target, retain_original_prediction = collect_predictive(
        encoder, target_encoder, predictor, test_set, retain_test_indices,
        args.unseen_masks, args.batch_size, args.seed + 10_000,
        train_config.target_patches, device,
    )
    evaluation_cost = conditional_cost(original_forget_context, donor_context)
    if args.no_mask_conditioning:
        evaluation_plan = donor_plan(
            evaluation_cost, method="sinkhorn", tau=args.tau, top_k=args.top_k,
        )
    else:
        evaluation_plan = mask_conditioned_plan(
            evaluation_cost,
            torch.arange(args.unseen_masks).repeat_interleave(len(forget_test_indices)),
            torch.arange(args.unseen_masks).repeat_interleave(len(retain_indices)),
            method="sinkhorn", tau=args.tau, top_k=args.top_k,
        )
    counterfactual_target = barycentric_targets(
        evaluation_plan, donor_target.flatten(1),
    ).reshape_as(original_forget_target)
    with torch.no_grad():
        module.weight.copy_(merged_weight.to(device))
    probe_train_edited, _ = extract_embeddings(encoder, train_set, probe_indices, args.batch_size, device)
    test_edited, _ = extract_embeddings(encoder, test_set, test_indices, args.batch_size, device)
    _edited_forget_context, _edited_forget_target, edited_forget_prediction = collect_predictive(
        encoder, target_encoder, predictor, test_set, forget_test_indices,
        args.unseen_masks, args.batch_size, args.seed + 10_000,
        train_config.target_patches, device,
    )
    _retain_edited_context, _retain_edited_target, retain_edited_prediction = collect_predictive(
        encoder, target_encoder, predictor, test_set, retain_test_indices,
        args.unseen_masks, args.batch_size, args.seed + 10_000,
        train_config.target_patches, device,
    )
    original_metrics = probe_metrics(probe_train_original, probe_labels, test_original, test_labels, args.forget_class)
    edited_metrics = probe_metrics(probe_train_edited, probe_labels, test_edited, test_labels, args.forget_class)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    edited_checkpoint = output / "edited.pth.tar"
    edited_state = copy.deepcopy(state)
    edited_state["encoder"] = {
        name: value.detach().cpu() for name, value in encoder.state_dict().items()
    }
    edited_state["cpt_jepa"] = {
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "layer": args.layer, "rank": solution.rank,
        "forget_keys_sha256": _keys_hash(forget_keys),
        "retain_keys_sha256": _keys_hash(retain_keys),
    }
    torch.save(edited_state, edited_checkpoint)
    transport_report = asdict(diagnostics(plan, cost))
    report = {
        "status": "complete",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "edited_checkpoint": str(edited_checkpoint),
        "edited_checkpoint_sha256": sha256_file(edited_checkpoint),
        "layer": args.layer,
        "num_forget": len(forget_indices),
        "num_retain": len(retain_indices),
        "num_masks": args.num_masks,
        "mask_conditioned_transport": not args.no_mask_conditioning,
        "solver": solution.solver,
        "rank": solution.rank,
        "objective_before": solution.objective_before,
        "objective_after": solution.objective_after,
        "relative_weight_norm": relative_weight_norm(solution.delta_weight, original_weight.cpu()),
        "transport": transport_report,
        "original_probe": original_metrics,
        "edited_fresh_probe": edited_metrics,
        "predictive_similarity": {
            "original_forget_to_original_target": predictive_similarity(
                original_forget_prediction, original_forget_target,
            ),
            "edited_forget_to_original_target": predictive_similarity(
                edited_forget_prediction, original_forget_target,
            ),
            "original_forget_to_counterfactual_target": predictive_similarity(
                original_forget_prediction, counterfactual_target,
            ),
            "edited_forget_to_counterfactual_target": predictive_similarity(
                edited_forget_prediction, counterfactual_target,
            ),
            "original_retain_to_target": predictive_similarity(
                retain_original_prediction, retain_original_target,
            ),
            "edited_retain_to_target": predictive_similarity(
                retain_edited_prediction, retain_original_target,
            ),
        },
        "forget_accuracy_change": edited_metrics["forget_accuracy"] - original_metrics["forget_accuracy"],
        "retain_accuracy_change": edited_metrics["retain_accuracy"] - original_metrics["retain_accuracy"],
        "runtime_seconds": time.perf_counter() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.experiment_id:
        similarity = report["predictive_similarity"]
        append_result(args.results, {
            "experiment_id": args.experiment_id,
            "git_commit": git_commit(),
            "dataset": "cifar100",
            "model": train_config.model,
            "checkpoint_hash": report["checkpoint_sha256"],
            "forget_target": args.forget_class,
            "seed": args.seed,
            "method": "cpt-jepa",
            "num_forget_calibration": len(forget_indices),
            "num_retain_calibration": len(retain_indices),
            "num_masks": args.num_masks,
            "transport_K": args.top_k,
            "transport_tau": args.tau,
            "lambda": args.retain_lambda,
            "gamma": args.ridge_gamma,
            "edited_layers": args.layer,
            "rank": solution.rank,
            "retain_accuracy": edited_metrics["retain_accuracy"],
            "linear_recovery": edited_metrics["forget_accuracy"],
            "original_target_predictability": similarity["edited_forget_to_original_target"],
            "counterfactual_target_predictability": similarity["edited_forget_to_counterfactual_target"],
            "retain_predictability": similarity["edited_retain_to_target"],
            "runtime_seconds": report["runtime_seconds"],
            "relative_weight_norm": report["relative_weight_norm"],
            "checkpoint_path": str(edited_checkpoint),
            "status": "complete",
        })
    return report


def _keys_hash(keys: list[tuple[int, int]]) -> str:
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--checkpoint", required=True)
    result.add_argument("--output", required=True)
    result.add_argument("--experiment-id")
    result.add_argument("--results", default="RESULTS.csv")
    result.add_argument("--data-root", default="data/raw")
    result.add_argument("--forget-class", type=int, default=0)
    result.add_argument("--layer", default="blocks.10.mlp.fc2")
    result.add_argument("--num-forget", type=int, default=32)
    result.add_argument("--retain-per-class", type=int, default=2)
    result.add_argument("--probe-per-class", type=int, default=50)
    result.add_argument("--num-masks", type=int, default=8)
    result.add_argument("--unseen-masks", type=int, default=4)
    result.add_argument("--no-mask-conditioning", action="store_true")
    result.add_argument("--top-k", type=int, default=32)
    result.add_argument("--tau", type=float, default=0.05)
    result.add_argument("--retain-lambda", type=float, default=10.0)
    result.add_argument("--ridge-gamma", type=float, default=1e-3)
    result.add_argument("--rank", type=int, default=16)
    result.add_argument("--max-retain-tokens", type=int, default=20000)
    result.add_argument("--batch-size", type=int, default=128)
    result.add_argument("--seed", type=int, default=0)
    return result


def main() -> None:
    args = parser().parse_args()
    print(json.dumps(run(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
