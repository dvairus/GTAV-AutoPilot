# GTA V AutoPilot

Trained a neural network to drive in GTA V using structured game state. Video Demo: https://youtu.be/SzKEta3Nazg

The policy is a small MLP that reads a 26-dimensional state vector (road waypoints, nearby entities, ego dynamics) broadcast by a C# mod and outputs steering, throttle, and brake via a virtual Xbox controller.

```
GTA V mod (C#) → UDP → MLP policy (PyTorch) → vgamepad → GTA V
```

---

## Architecture

```
State (26 floats) → 256 → ReLU → 256 → ReLU → 128 → ReLU → 3 outputs
                                                              ↓
                                               tanh(steering), sigmoid(throttle), sigmoid(brake)
```

**Training pipeline:**
1. **Behavioral Cloning** — supervised training on human gameplay recordings
2. **PPO fine-tuning** — online RL against live GTA V using Stable-Baselines3

---

## State Vector (26 floats)

| Group | Fields |
|---|---|
| Ego dynamics (3) | `speed` (signed, m/s), `steering_angle`, `yaw_rate` |
| Road geometry (2) | `road_center_offset`, `lane_heading_error` (wp0→wp1 direction) |
| Waypoints (8) | 4 × `(lat, fwd)` — snapped to nav mesh nodes |
| Vehicles / peds (6) | 3 nearest × `(lat, lon)`, sorted by distance |
| Props / objects (6) | 3 nearest ahead × `(lat, lon)`, sorted by distance |
| Safety (1) | `collision` — impact severity [0, 1] |

UDP packet: 30 floats + 4-byte magic `"GTAP"` = 124 bytes at 10 TPS on `localhost:9877`.

See [FEATURES.md](FEATURES.md) for the full packet layout.

---

## Prerequisites

### GTA V mod
- GTA V (PC)
- [ScriptHookV](http://www.dev-c.com/gtav/scripthookv/) — `.dll` + `.asi` in GTA root
- [ScriptHookVDotNet v3](https://github.com/scripthookvdotnet/scripthookvdotnet/releases) — `.dll` + `.asi` + `.ini` in GTA root
- [ViGEmBus](https://github.com/nefarius/ViGEmBus/releases) — virtual gamepad driver

### Python
- Python 3.11+ (tested with Miniconda)
- Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Setup

### 1. Build and install the mod

```bash
# Copy ScriptHookVDotNet3.dll into mod/lib/ first (from SHVDN3 release)
cd mod
dotnet build
# Copy mod/dist/AutoPilot.dll → <GTA V>\scripts\AutoPilot.dll
```

### 2. Verify the mod is working

Launch GTA V, load a save, get in a vehicle, then run:

```bash
python capture/udp_viewer.py
```

You should see live state data updating at ~10 Hz.

---

## Usage

### Collect training data

```bash
python capture/capture.py --spawnpoints
```

Writes `data/session_YYYYMMDD_HHMMSS/telemetry.csv`. Drive varied routes — highways, city streets, mountain roads. Over-represent turns and corrections; avoid extended stops.

Use `capture/coord_viewer.py` to record spawn point coordinates for `config.json`.

### Train the BC model

```bash
python training/train_bc.py --data-dir data --epochs 50
```

Saves `checkpoints/best_bc.pt` and `checkpoints/scaler.joblib`.

### Run inference (demo)

```bash
# BC checkpoint
python demo.py checkpoints/best_bc.pt

# PPO checkpoint
python demo.py checkpoints/ppo_live_final.zip
```

Press **Enter** to reset to the next spawn point. Press **Ctrl+C** to quit.

Options: `--ema 0.5` (output smoothing), `--no-gamepad` (dry run), `--waypoints N` (use first N waypoints).

### RL fine-tuning (PPO)

Requires GTA V running with the mod and run as Administrator (ViGEmBus requirement).

```bash
python training/train_ppo_live.py --total-timesteps 200000 --no-wandb
```

Checkpoints every 10k steps to `checkpoints/ppo_live_*.zip`.

### Monitor reward terms live

```bash
python capture/reward_viewer.py
```

Shows all raw state values and the contribution of each reward term in real time.

---

## Project Structure

```
gta-autopilot/
├── mod/                     # C# SHVDN3 mod
│   ├── AutoPilotMod.cs
│   └── AutoPilot.csproj
├── capture/                 # Data collection tools
│   ├── capture.py           # CSV logger
│   ├── udp_viewer.py        # Live state display
│   ├── reward_viewer.py     # Live reward breakdown
│   └── coord_viewer.py      # Record spawn point coordinates
├── dataset/                 # PyTorch Dataset + preprocessing
│   └── gta_dataset.py
├── model/                   # MLP policy definition
│   └── policy.py
├── training/                # Training scripts
│   ├── train_bc.py          # Behavioral cloning
│   └── train_ppo_live.py    # Online PPO against live GTA V
├── rl/                      # RL components
│   ├── reward.py            # Reward function
│   ├── gta_live_env.py      # Gymnasium env (live)
│   ├── gta_env.py           # Gymnasium env (replay, offline)
│   └── bc_feature_extractor.py  # SB3 feature extractor (BC warmstart)
├── control/                 # Inference
│   ├── infer.py             # Live inference loop
│   └── straight_line_test.py    # Gamepad sanity check
├── demo.py                  # Run any checkpoint in GTA V
├── config.json              # Spawn points
├── FEATURES.md              # Full state vector / packet spec
└── requirements.txt
```

---

## Reward Function

```
reward = progress_weight  * min(speed, adaptive_target) * cos(heading)
       - heading_weight   * |lane_heading_error|          (×0.2 when entity ahead)
       - proximity_weight / bumper_distance               (when entity ahead in path)
       - collision_weight * collision_severity            (terminates at severity > 0.7)
       - off_road_penalty                                 (flat)
       - min_speed_weight * (min_speed - speed)           (when below floor)
       - jerk_weight * |Δsteering|
       - simultaneous_pedal_weight * min(throttle, brake)
```

`adaptive_target` scales the speed cap down linearly as bumper-to-bumper distance closes from 15m to 0, creating a braking gradient without a separate speed controller.

Default weights: `progress=1.0`, `heading=2.5`, `proximity=7.5`, `collision=5.0`, `off_road=5.0`.

---

## License

MIT
