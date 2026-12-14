# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity command and terrain curricula for locomotion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CurriculumTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# Reserved
def terrain_levels_vel(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Curriculum based on the distance the robot walked when commanded to move at a desired velocity.

    This term is used to increase the difficulty of the terrain when the robot walks far enough and decrease the
    difficulty when the robot walks less than half of the distance required by the commanded velocity.

    .. note::
        It is only possible to use this term with the terrain type ``generator``. For further information
        on different terrain types, check the :class:`isaaclab.terrains.TerrainImporter` class.

    Returns:
        The mean terrain level for the given environment ids.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    # compute the distance the robot walked
    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    # robots that walked far enough progress to harder terrains
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    # robots that walked less than half of their required distance go to simpler terrains
    move_down = distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())


def terrain_levels(env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> torch.Tensor:
    """Promote robots that cross half a tile once forward speed reaches its full range."""
    terrain = env.scene.terrain
    # Without a command curriculum, the full speed range is available from the start.
    if getattr(env, "command_curriculum_ratio", 1.0) > 0.98:
        displacement = env.scene["robot"].data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
        move_up = displacement.norm(dim=1) > terrain.cfg.terrain_generator.size[0] / 2
        terrain.update_env_origins(env_ids, move_up, torch.zeros_like(move_up))
    return terrain.terrain_levels.float().mean()


class command_curriculum(ManagerTermBase):
    """Expand the forward velocity range as tracking improves."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.command_ranges = env.command_manager.get_term("base_velocity").cfg.ranges
        self.full_lin_vel_x_range = self.command_ranges.lin_vel_x
        self.tracking_root_lin_vel_reward = torch.zeros(env.num_envs, device=env.device)
        env.command_curriculum_ratio = cfg.params["init_command_curriculum"]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        init_command_curriculum: float,
        curriculum_threshold: float,
        update_interval_s: float,
    ) -> float:
        # Curriculum runs before RewardManager.reset clears the weighted episode sums.
        reward_name = "track_lin_vel_xy_exp"
        episode_rewards = env.reward_manager._episode_sums[reward_name][env_ids]
        self.tracking_root_lin_vel_reward[env_ids] = episode_rewards.mean() / env.max_episode_length_s
        update_interval_steps = max(1, round(update_interval_s / env.step_dt))
        if env.command_curriculum_ratio < 0.98 and env.common_step_counter % update_interval_steps == 0:
            reward_weight = env.reward_manager.get_term_cfg(reward_name).weight
            reward_threshold = (curriculum_threshold - 0.1 * env.command_curriculum_ratio) * reward_weight
            if self.tracking_root_lin_vel_reward.mean() > reward_threshold:
                env.command_curriculum_ratio = min(1.0, env.command_curriculum_ratio + 0.05)
                self.tracking_root_lin_vel_reward.zero_()

        min_vel_x, max_vel_x = self.full_lin_vel_x_range
        self.command_ranges.lin_vel_x = (min_vel_x, max_vel_x * env.command_curriculum_ratio)
        return env.command_curriculum_ratio
