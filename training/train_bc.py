#!/usr/bin/env python3
"""
Behavioral Cloning training.
Usage:
    PYTHONPATH=. python training/train_bc.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Optional W&B
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from dataset import GTAStateDataset, load_sessions
from model import create_policy


def huber_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Huber loss with per-output weighting (steering weighted higher)."""
    delta = 1.0
    diff = pred - target
    abs_diff = diff.abs()
    quad = 0.5 * diff ** 2
    linear = delta * (abs_diff - 0.5 * delta)
    loss = torch.where(abs_diff <= delta, quad, linear)
    return (loss * weight).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data", help="Path to data dir")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-frac", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    parser.add_argument("--wandb-project", type=str, default="gta-autopilot")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint (e.g. checkpoints/best_bc.pt)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if HAS_WANDB and not args.no_wandb:
        wandb.init(project=args.wandb_project, config=vars(args))
        wandb.define_metric("bc/epoch", step_metric="bc/epoch")
        wandb.define_metric("bc/train_loss", step_metric="bc/epoch")
        wandb.define_metric("bc/val_loss", step_metric="bc/epoch")

    # Datasets
    train_ds = GTAStateDataset(
        args.data_dir, split="train", train_frac=args.train_frac,
        augment=True, seed=args.seed
    )
    scaler = train_ds.get_scaler()

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=True
    )

    # Resume or init
    import joblib
    scaler_path = out_dir / "scaler.joblib"
    start_epoch = 0

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu")
        model = create_policy()
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        if Path(ckpt.get("scaler_path", "")).exists():
            scaler = joblib.load(ckpt["scaler_path"])
        print(f"Resumed from {args.resume} at epoch {start_epoch}")
    else:
        model = create_policy()

    joblib.dump(scaler, scaler_path)
    val_ds = GTAStateDataset(
        args.data_dir, split="val", train_frac=args.train_frac,
        scaler=scaler, seed=args.seed
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs
    )

    # Steering weighted 3× higher than throttle/brake
    action_weights = torch.tensor([3.0, 1.0, 1.0], dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    action_weights = action_weights.to(device)

    best_val = float("inf")
    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        for states, actions in train_loader:
            states = (states if isinstance(states, torch.Tensor) else torch.from_numpy(states)).float().to(device)
            actions = (actions if isinstance(actions, torch.Tensor) else torch.from_numpy(actions)).float().to(device)
            pred = model(states)
            loss = huber_loss(pred, actions, action_weights)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for states, actions in val_loader:
                states = (states if isinstance(states, torch.Tensor) else torch.from_numpy(states)).float().to(device)
                actions = (actions if isinstance(actions, torch.Tensor) else torch.from_numpy(actions)).float().to(device)
                pred = model(states)
                val_loss += huber_loss(pred, actions, action_weights).item()
        val_loss /= len(val_loader)

        if val_loss < best_val:
            best_val = val_loss
            ckpt = {
                "epoch": epoch, "model_state": model.state_dict(),
                "scaler_path": str(scaler_path),
            }
            torch.save(ckpt, out_dir / "best_bc.pt")

        log = {"bc/epoch": epoch, "bc/train_loss": train_loss, "bc/val_loss": val_loss}
        if HAS_WANDB and not args.no_wandb:
            wandb.log(log)
        print(f"Epoch {epoch+1}/{args.epochs}  train={train_loss:.4f}  val={val_loss:.4f}")

    # Save final
    torch.save({
        "epoch": args.epochs - 1, "model_state": model.state_dict(),
        "scaler_path": str(scaler_path),
    }, out_dir / "last_bc.pt")

    print(f"Done. Best val loss: {best_val:.4f}")
    print(f"Checkpoints: {out_dir}")
    print(f"Scaler: {scaler_path}")


if __name__ == "__main__":
    main()
