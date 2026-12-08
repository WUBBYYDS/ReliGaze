"""Training entry point for ReliGaze (final OCER-R2 model).

Usage:
    python train.py --config configs/train.yaml --fold 0

Follows the paper's protocol: subject-wise 3-fold cross-validation on IVGaze
(normalized view), and two-stage training -- the first ``stage1_epochs`` epochs
disable the occlusion gate and LBSW (stage 1), after which c conditions the
OC-MoE gate and bounded soft weighting is active (stage 2).
"""

import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
import yaml

from data.reader_occ import loader_occ
from models import ReliGaze


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def split_folds(origin_files, norm_files, fold):
    """Hold out ``fold`` for validation, use the other two for training."""
    train_o = [f for i, f in enumerate(origin_files) if i != fold]
    train_n = [f for i, f in enumerate(norm_files) if i != fold]
    return train_o, train_n, origin_files[fold], norm_files[fold]


def angle_error_deg(pred, target):
    """Mean 3D angular error in degrees (evaluation metric)."""
    pp, yp = pred[:, 0], pred[:, 1]
    pt, yt = target[:, 0], target[:, 1]
    v1 = torch.stack([-torch.cos(pp) * torch.sin(yp), -torch.sin(pp),
                      -torch.cos(pp) * torch.cos(yp)], -1)
    v2 = torch.stack([-torch.cos(pt) * torch.sin(yt), -torch.sin(pt),
                      -torch.cos(pt) * torch.cos(yt)], -1)
    cos = (v1 * v2).sum(-1).clamp(-1, 1)
    return torch.acos(cos).mean().item() * 180.0 / math.pi


def validate(model, loader, device):
    model.eval()
    errs, total = 0.0, 0
    with torch.no_grad():
        for data_batch, anno in loader:
            batch = {k: v.to(device, non_blocking=True)
                     for k, v in data_batch.items() if torch.is_tensor(v)}
            target = anno["normGaze"].to(device, non_blocking=True)
            pred = model.predict(batch)
            bs = pred.size(0)
            errs += angle_error_deg(pred, target) * bs
            total += bs
    return errs / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--fold", type=int, default=0, choices=[0, 1, 2])
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)["train"]
    setup_seed(cfg["seed"])
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    d = cfg["data"]
    train_o, train_n, val_o, val_n = split_folds(
        d["origin_folds"], d["norm_folds"], args.fold)

    train_loader = loader_occ(d["images"], train_o, train_n, cfg["batch_size"],
                              shuffle=True, num_workers=d["num_workers"],
                              drop_last=True, header=d["header"])
    val_loader = loader_occ(d["images"], val_o, val_n, cfg["batch_size"],
                            shuffle=False, num_workers=d["num_workers"],
                            drop_last=False, header=d["header"])

    model = ReliGaze(device=str(device), use_se=cfg["model"]["use_se"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)
    scaler = GradScaler()

    save_dir = cfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    best, stage1 = float("inf"), cfg["stage1_epochs"]

    for epoch in range(1, cfg["epochs"] + 1):
        stage = 1 if epoch <= stage1 else 2
        model.train()
        running = 0.0
        for data_batch, anno in train_loader:
            batch = {k: v.to(device, non_blocking=True)
                     for k, v in data_batch.items() if torch.is_tensor(v)}
            anno = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in anno.items()}

            optimizer.zero_grad(set_to_none=True)
            with autocast():
                loss, _ = model.compute_loss(batch, anno, stage=stage)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * batch["norm_face"].size(0)

        scheduler.step()
        mae = validate(model, val_loader, device)
        tag = "stage1" if stage == 1 else "stage2"
        print(f"fold {args.fold} | ep {epoch:3d} [{tag}] | loss {running/len(train_loader.dataset):.4f} "
              f"| val MAE {mae:.3f} | lr {scheduler.get_last_lr()[0]:.2e}", flush=True)
        if mae < best:
            best = mae
            torch.save(model.state_dict(), os.path.join(save_dir, f"reli_gaze_fold{args.fold}.pt"))
    print(f"fold {args.fold} best val MAE = {best:.3f} deg")


if __name__ == "__main__":
    main()
