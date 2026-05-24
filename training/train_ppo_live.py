#!/usr/bin/env python3
"""
train_ppo_live.py — Online PPO fine-tuning against live GTA V.

Requires:
  - GTA V running with AutoPilot mod (AutoPilot.dll in scripts/)
  - vgamepad + ViGEmBus installed
  - Run as Administrator

Usage:
  python training/train_ppo_live.py --total-timesteps 200000 --no-wandb
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

try:
    import wandb
    from wandb.integration.sb3 import WandbCallback
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from rl.gta_live_env import GTALiveEnv
from rl.bc_feature_extractor import BCFeatureExtractor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-checkpoint",   default="checkpoints/best_bc.pt")
    parser.add_argument("--scaler",           default="checkpoints/scaler.joblib")
    parser.add_argument("--out-dir",          default="checkpoints")
    parser.add_argument("--total-timesteps",  type=int, default=200_000)
    parser.add_argument("--n-steps",          type=int, default=256,
                        help="Rollout steps per PPO update (~25s at 10 TPS)")
    parser.add_argument("--episode-steps",    type=int, default=1200,
                        help="Max steps per episode (120s at 10 TPS)")
    parser.add_argument("--resume",           default=None,
                        help="Resume from a PPO checkpoint .zip (e.g. checkpoints/ppo_live_final.zip)")
    parser.add_argument("--no-wandb",         action="store_true")
    parser.add_argument("--wandb-project",    default="gta-autopilot")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler = joblib.load(args.scaler)
    print(f"Scaler loaded: {args.scaler}")

    config = json.loads((Path(__file__).resolve().parent.parent / "config.json").read_text())
    spawn_points = [tuple(pt) for pt in config["spawn_points"]]

    env = GTALiveEnv(scaler=scaler, episode_steps=args.episode_steps, spawn_points=spawn_points)
    print("GTALiveEnv ready. GTA V must be running with AutoPilot mod.\n")

    policy_kwargs = dict(
        features_extractor_class=BCFeatureExtractor,
        features_extractor_kwargs=dict(
            bc_checkpoint=args.bc_checkpoint,
            features_dim=128,
        ),
        net_arch=dict(pi=[], vf=[256, 128]),
    )

    callbacks = [
        CheckpointCallback(
            save_freq=10_000,
            save_path=str(out_dir),
            name_prefix="ppo_live",
            verbose=1,
        )
    ]

    if HAS_WANDB and not args.no_wandb:
        wandb.init(
            project=args.wandb_project,
            config=vars(args),
            sync_tensorboard=True,
        )
        callbacks.append(WandbCallback(verbose=2))

    if args.resume:
        model = PPO.load(args.resume, env=env, verbose=1)
        print(f"Resumed from {args.resume}")
    else:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=args.n_steps,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=policy_kwargs,
            verbose=1,
        )

    print(f"Starting PPO — {args.total_timesteps:,} timesteps")
    print(f"  Update every: {args.n_steps} steps (~{args.n_steps/10:.0f}s gameplay)")
    print(f"  Episode max:  {args.episode_steps} steps ({args.episode_steps/10:.0f}s)")
    print(f"  Checkpoint:   every 10,000 steps → {out_dir}/ppo_live_*.zip\n")

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        final = out_dir / "ppo_live_final"
        model.save(str(final))
        print(f"Model saved to {final}.zip")
        env.close()


if __name__ == "__main__":
    main()
