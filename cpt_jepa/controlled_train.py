"""Resumable CIFAR-100 I-JEPA training and retrain-without-class oracle."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class TrainConfig:
    output: str
    data_root: str
    model: str = "vit_small"
    patch_size: int = 4
    predictor_depth: int = 6
    predictor_dim: int = 192
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 0.04
    context_patches: int = 40
    target_patches: int = 16
    seed: int = 0
    omit_class: int | None = None
    num_workers: int = 8
    checkpoint_every: int = 5
    max_steps: int | None = None
    variance_weight: float = 1.0
    covariance_weight: float = 0.01
    shared_mask_across_batch: bool = True
    global_invariance_weight: float = 25.0
    global_variance_weight: float = 25.0
    global_covariance_weight: float = 1.0


class TwoViewTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, image):
        return self.transform(image), self.transform(image)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_models(config: TrainConfig, device: torch.device):
    from src.models import vision_transformer as vit

    encoder = vit.__dict__[config.model](img_size=[32], patch_size=config.patch_size)
    predictor = vit.vit_predictor(
        num_patches=encoder.patch_embed.num_patches,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=config.predictor_dim,
        depth=config.predictor_depth,
        num_heads=max(3, encoder.num_heads // 2),
    )
    target_encoder = copy.deepcopy(encoder)
    for parameter in target_encoder.parameters():
        parameter.requires_grad = False
    return encoder.to(device), predictor.to(device), target_encoder.to(device)


def sample_masks(
    batch_size: int,
    num_patches: int,
    context_patches: int,
    target_patches: int,
    *,
    device: torch.device,
    generator: torch.Generator,
    shared_across_batch: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if context_patches + target_patches > num_patches:
        raise ValueError("context and target masks must not overlap")
    if shared_across_batch:
        orders = torch.randperm(num_patches, generator=generator).unsqueeze(0).repeat(batch_size, 1)
    else:
        orders = torch.stack([torch.randperm(num_patches, generator=generator) for _ in range(batch_size)])
    context = orders[:, :context_patches].sort(dim=1).values.to(device)
    target = orders[:, context_patches:context_patches + target_patches].sort(dim=1).values.to(device)
    return context, target


def dataset(config: TrainConfig):
    augmentation = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    base = datasets.CIFAR100(
        config.data_root, train=True, download=True,
        transform=TwoViewTransform(augmentation),
    )
    if config.omit_class is None:
        return base
    indices = [index for index, target in enumerate(base.targets) if target != config.omit_class]
    return Subset(base, indices)


def save_checkpoint(
    path: Path,
    epoch: int,
    global_step: int,
    encoder,
    predictor,
    target_encoder,
    optimizer,
    scheduler,
    config: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "encoder": encoder.state_dict(),
        "predictor": predictor.state_dict(),
        "target_encoder": target_encoder.state_dict(),
        "opt": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": asdict(config),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
    }, temporary)
    temporary.replace(path)


def variance_covariance_loss(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """VICReg-style anti-collapse terms over batch and target-token axes."""
    flattened = features.float().reshape(-1, features.shape[-1])
    centered = flattened - flattened.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
    variance = torch.relu(1.0 - std).mean()
    covariance = centered.T @ centered / max(1, len(centered) - 1)
    off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance_penalty = off_diagonal.square().sum() / features.shape[-1]
    return variance, covariance_penalty


def train(config: TrainConfig) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("controlled training requires CUDA")
    seed_everything(config.seed)
    device = torch.device("cuda")
    output = Path(config.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True) + "\n")
    training_set = dataset(config)
    loader_generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        training_set, batch_size=config.batch_size, shuffle=True, drop_last=True,
        num_workers=config.num_workers, pin_memory=True, persistent_workers=config.num_workers > 0,
        generator=loader_generator,
    )
    encoder, predictor, target_encoder = build_models(config, device)
    parameters = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = config.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps))
    checkpoint = output / "latest.pth.tar"
    start_epoch = global_step = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        encoder.load_state_dict(state["encoder"])
        predictor.load_state_dict(state["predictor"])
        target_encoder.load_state_dict(state["target_encoder"])
        optimizer.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, global_step = state["epoch"], state["global_step"]
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    mask_generator = torch.Generator().manual_seed(config.seed + global_step)
    log_path = output / "metrics.jsonl"
    started = time.perf_counter()
    encoder.train()
    predictor.train()
    target_encoder.eval()
    stopped_early = False
    for epoch in range(start_epoch, config.epochs):
        epoch_loss = epoch_jepa = epoch_variance = epoch_covariance = 0.0
        epoch_invariance = 0.0
        batches = 0
        for image_views, _labels in loader:
            images = image_views[0].to(device, non_blocking=True)
            images_second = image_views[1].to(device, non_blocking=True)
            masks_context, masks_target = sample_masks(
                images.shape[0], encoder.patch_embed.num_patches, config.context_patches,
                config.target_patches, device=device, generator=mask_generator,
                shared_across_batch=config.shared_mask_across_batch,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                target = target_encoder(images)
                target = F.layer_norm(target, (target.shape[-1],))
                from src.masks.utils import apply_masks
                target = apply_masks(target, [masks_target])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                context = encoder(images, masks_context)
                prediction = predictor(context, masks_context, masks_target)
                jepa_loss = F.smooth_l1_loss(prediction, target)
                global_first = encoder(images).mean(dim=1)
                global_second = encoder(images_second).mean(dim=1)
                global_first = F.layer_norm(global_first, (global_first.shape[-1],))
                global_second = F.layer_norm(global_second, (global_second.shape[-1],))
                invariance_loss = F.mse_loss(global_first, global_second)
                first_variance, first_covariance = variance_covariance_loss(global_first)
                second_variance, second_covariance = variance_covariance_loss(global_second)
                variance_loss = (first_variance + second_variance) / 2
                covariance_loss = (first_covariance + second_covariance) / 2
                loss = (
                    jepa_loss
                    + config.global_invariance_weight * invariance_loss
                    + config.global_variance_weight * variance_loss
                    + config.global_covariance_weight * covariance_loss
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            momentum = 1.0 - (1.0 - 0.996) * (math.cos(math.pi * global_step / max(1, total_steps)) + 1) / 2
            with torch.no_grad():
                for online, ema in zip(encoder.parameters(), target_encoder.parameters(), strict=True):
                    ema.mul_(momentum).add_(online.detach(), alpha=1.0 - momentum)
            global_step += 1
            epoch_loss += float(loss.detach())
            epoch_jepa += float(jepa_loss.detach())
            epoch_invariance += float(invariance_loss.detach())
            epoch_variance += float(variance_loss.detach())
            epoch_covariance += float(covariance_loss.detach())
            batches += 1
            if config.max_steps is not None and global_step >= config.max_steps:
                stopped_early = True
                break
        record = {
            "epoch": epoch + 1, "global_step": global_step,
            "loss": epoch_loss / max(1, batches),
            "jepa_loss": epoch_jepa / max(1, batches),
            "invariance_loss": epoch_invariance / max(1, batches),
            "variance_loss": epoch_variance / max(1, batches),
            "covariance_loss": epoch_covariance / max(1, batches),
            "learning_rate": scheduler.get_last_lr()[0],
            "runtime_seconds": time.perf_counter() - started,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        save_checkpoint(
            checkpoint, epoch + 1, global_step, encoder, predictor, target_encoder,
            optimizer, scheduler, config,
        )
        if (epoch + 1) % config.checkpoint_every == 0:
            save_checkpoint(
                output / f"epoch-{epoch + 1:04d}.pth.tar", epoch + 1, global_step,
                encoder, predictor, target_encoder, optimizer, scheduler, config,
            )
        if stopped_early:
            break
    summary = {
        "status": "smoke_complete" if stopped_early else "complete",
        "epochs_completed": epoch + 1,
        "global_step": global_step,
        "checkpoint": str(checkpoint),
        "runtime_seconds": time.perf_counter() - started,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--output", required=True)
    result.add_argument("--data-root", default="data/raw")
    result.add_argument("--model", default="vit_small", choices=("vit_tiny", "vit_small"))
    result.add_argument("--epochs", type=int, default=100)
    result.add_argument("--batch-size", type=int, default=256)
    result.add_argument("--learning-rate", type=float, default=1e-3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--omit-class", type=int)
    result.add_argument("--num-workers", type=int, default=8)
    result.add_argument("--checkpoint-every", type=int, default=5)
    result.add_argument("--max-steps", type=int)
    result.add_argument("--variance-weight", type=float, default=1.0)
    result.add_argument("--covariance-weight", type=float, default=0.01)
    result.add_argument("--global-invariance-weight", type=float, default=25.0)
    result.add_argument("--global-variance-weight", type=float, default=25.0)
    result.add_argument("--global-covariance-weight", type=float, default=1.0)
    return result


def main() -> None:
    args = parser().parse_args()
    config = TrainConfig(
        output=args.output, data_root=args.data_root, model=args.model,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        seed=args.seed, omit_class=args.omit_class, num_workers=args.num_workers,
        checkpoint_every=args.checkpoint_every, max_steps=args.max_steps,
        variance_weight=args.variance_weight, covariance_weight=args.covariance_weight,
        global_invariance_weight=args.global_invariance_weight,
        global_variance_weight=args.global_variance_weight,
        global_covariance_weight=args.global_covariance_weight,
    )
    print(json.dumps(train(config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
