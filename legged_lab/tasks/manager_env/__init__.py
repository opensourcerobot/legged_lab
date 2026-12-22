# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="My-Isaac-manager-Locomotion",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.locomotion_env_cfg:LocomotionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LocomotionPPORunnerCfg",
    },
)


gym.register(
    id="My-Isaac-manager-Locomotion-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.locomotion_env_cfg:LocomotionEnvCfg_Play",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LocomotionPPORunnerCfg",
    },
)


gym.register(
    id="My-Isaac-manager-AMP",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_env_cfg:AmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_amp_ppo_cfg:AmpPPORunnerCfg",
    },
)


gym.register(
    id="My-Isaac-manager-AMP-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.amp_env_cfg:AmpEnvCfg_Play",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_amp_ppo_cfg:AmpPPORunnerCfg",
    },
)
