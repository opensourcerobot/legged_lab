# Legged Lab

Train and replay Unitree G1 policies in Isaac Lab with PPO on rough terrain or AMP on flat ground.

## Installation

The local environment uses Isaac Sim 5.1.0 and Isaac Lab 2.2.1.

Activate your [Isaac Lab environment](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) and run these commands from the repository root.

```bash
pip install -e .
pip install -e ./rsl_rl
pip install -e ./amp_rsl_rl
```

## Train

```bash
# Locomotion (PPO)
python legged_lab/scripts/train.py --task=My-Isaac-manager-Locomotion --num_envs=4096 --max_iterations=50000 --headless

# AMP
python legged_lab/scripts/train.py --task=My-Isaac-manager-AMP --num_envs=4096 --max_iterations=50000 --headless
```

AMP uses four walking clips from `amp_dataset/g1/npy`. Set the clips and weights in [rsl_amp_ppo_cfg.py](legged_lab/tasks/manager_env/agents/rsl_amp_ppo_cfg.py).

## Play and export

Each command loads the latest checkpoint for its task and exports `policy.pt` and `policy.onnx` to the run's `exported/` directory.

```bash
# Locomotion (PPO)
python legged_lab/scripts/play.py --task=My-Isaac-manager-Locomotion-Play --num_envs=1

# AMP
python legged_lab/scripts/play.py --task=My-Isaac-manager-AMP-Play --num_envs=1
```

## TensorBoard

```bash
tensorboard --logdir logs/rsl_rl
```
