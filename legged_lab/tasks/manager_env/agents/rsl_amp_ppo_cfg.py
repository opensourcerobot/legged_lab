# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class AmpPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 1000
    experiment_name = "manager_amp"
    empirical_normalization = False
    clip_actions = 100.0
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMP_PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
    discriminator = {
        "hidden_dims": [512, 256],
        "reward_scale": 1.0,
        # Choose between BCEWithLogits or Wasserstein
        "loss_type": "BCEWithLogits",
        "empirical_normalization": False,
    }

    amp_data_path = str(Path(__file__).resolve().parents[4] / "amp_dataset" / "g1" / "npy")
    dataset_names = ["walk1_subject1_sliced", "walk3_subject1_sliced", "walk3_subject2_sliced", "walk3_subject4_sliced"]
    dataset_weights = [1.0, 1.0, 1.0, 1.0]
    slow_down_factor = 1.0
