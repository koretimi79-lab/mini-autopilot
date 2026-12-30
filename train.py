"""Train the vision network.

python train.py                  # the real model, saved to models/vision.pt
python train.py --data centered   # the comparison model that never sees a mistake
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from autopilot.perception import PATH_DISTANCES, VisionNet

NAMES = {"varied": ("train", "vision"), "centered": ("train_centered", "vision_centered")}


def load(name):
    saved = np.load(f"data/{name}.npz")
    images = torch.from_numpy(saved["images"]).permute(0, 3, 1, 2).contiguous()
    return images, torch.from_numpy(saved["paths"]), torch.from_numpy(saved["leads"])


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def vary_lighting(images):
    """Random brightness, contrast and noise, so the network doesn't rely on exact colors."""
    shape = (len(images), 1, 1, 1)
    contrast = torch.empty(shape, device=images.device).uniform_(0.7, 1.3)
    brightness = torch.empty(shape, device=images.device).uniform_(-0.15, 0.15)
    noise = torch.randn_like(images) * 0.02
    return ((images - 0.5) * contrast + 0.5 + brightness + noise).clamp(0, 1)


def loss_function(predicted, path, lead):
    predicted_path, logit, log_gap = predicted
    present, gap = lead[:, 0], lead[:, 1]
    path_loss = F.smooth_l1_loss(predicted_path, path, beta=0.05)
    present_loss = F.binary_cross_entropy_with_logits(logit, present)
    gap_error = F.smooth_l1_loss(log_gap, gap.log(), beta=0.1, reduction="none")
    gap_loss = (gap_error * present).sum() / present.sum().clamp(min=1)  # only when a car is there
    return 10 * path_loss + 0.5 * present_loss + gap_loss


@torch.inference_mode()
def validate(net, data, device):
    net.eval()
    images, paths, leads = data
    outputs = [net(batch.to(device).float() / 255) for batch in images.split(500)]
    path, logit, log_gap = (torch.cat(part).cpu() for part in zip(*outputs, strict=True))
    miss = (path - paths).norm(dim=2) * torch.from_numpy(PATH_DISTANCES)
    present = leads[:, 0] > 0.5
    gap_miss = (log_gap.exp() - leads[:, 1]).abs() / leads[:, 1]
    return {
        "path_error_at_12m": miss[:, 2].mean().item(),
        "path_error_at_35m": miss[:, 7].mean().item(),
        "lead_accuracy": ((logit > 0) == present).float().mean().item(),
        "gap_error_percent": 100 * gap_miss[present].mean().item(),
    }


def train(data, epochs, batch_size=128):
    torch.manual_seed(0)
    data_name, model_name = NAMES[data]
    device = pick_device()
    images, paths, leads = load(data_name)
    validation = load("validation")
    net = VisionNet().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * (len(images) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=4e-3, total_steps=steps)
    print(f"Training on {device}: {len(images):,} images")

    for epoch in range(1, epochs + 1):
        net.train()
        started, total = time.time(), 0.0
        batches = torch.randperm(len(images)).split(batch_size)[: len(images) // batch_size]
        for pick in batches:
            batch = vary_lighting(images[pick].to(device).float() / 255)
            loss = loss_function(net(batch), paths[pick].to(device), leads[pick].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        scores = validate(net, validation, device)
        shown = "  ".join(f"{name} {value:.3f}" for name, value in scores.items())
        took = time.time() - started
        print(
            f"epoch {epoch:2}  loss {total / len(batches):.3f}  {shown}  ({took:.0f}s)", flush=True
        )

    Path("models").mkdir(exist_ok=True)
    torch.save(net.cpu().state_dict(), f"models/{model_name}.pt")
    scores = {name: round(value, 4) for name, value in scores.items()}
    Path(f"reports/{model_name}_validation.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=NAMES, default="varied")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    train(args.data, args.epochs)
