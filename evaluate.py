"""Evaluate a trained ReliGaze checkpoint.

Usage:
    python evaluate.py --checkpoint checkpoints/reli_gaze_fold0.pt \
        --config configs/train.yaml --fold 0

Reports mean 3D angular error and AP@k (fraction of samples with error < k
degrees), matching the paper's Table 1 protocol.
"""

import argparse
import math

import numpy as np
import torch
import yaml

from data.reader_occ import loader_occ
from train import split_folds
from models import ReliGaze


def per_sample_error_deg(pred, target):
    pp, yp = pred[:, 0], pred[:, 1]
    pt, yt = target[:, 0], target[:, 1]
    v1 = torch.stack([-torch.cos(pp) * torch.sin(yp), -torch.sin(pp),
                      -torch.cos(pp) * torch.cos(yp)], -1)
    v2 = torch.stack([-torch.cos(pt) * torch.sin(yt), -torch.sin(pt),
                      -torch.cos(pt) * torch.cos(yt)], -1)
    cos = (v1 * v2).sum(-1).clamp(-1, 1)
    return torch.acos(cos).cpu().numpy() * 180.0 / math.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--fold", type=int, default=0, choices=[0, 1, 2])
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = cfg["data"]
    _, _, val_o, val_n = split_folds(d["origin_folds"], d["norm_folds"], args.fold)
    loader = loader_occ(d["images"], val_o, val_n, cfg["batch_size"],
                        shuffle=False, num_workers=d["num_workers"],
                        drop_last=False, header=d["header"])

    model = ReliGaze(device=str(device), use_se=cfg["model"]["use_se"]).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    errors = []
    with torch.no_grad():
        for data_batch, anno in loader:
            batch = {k: v.to(device, non_blocking=True)
                     for k, v in data_batch.items() if torch.is_tensor(v)}
            target = anno["normGaze"].to(device, non_blocking=True)
            errors.append(per_sample_error_deg(model.predict(batch), target))
    errors = np.concatenate(errors)
    line = [f"fold {args.fold}: MAE = {errors.mean():.3f} deg"]
    for k in (2, 4, 6, 8):
        line.append(f"AP<{k} = {(errors < k).mean() * 100:.1f}%")
    print(" | ".join(line))


if __name__ == "__main__":
    main()
