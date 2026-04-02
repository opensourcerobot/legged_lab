# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils            # type: ignore
from isaaclab.assets import Articulation    # type: ignore
from isaaclab.envs import DirectRLEnv       # type: ignore
from isaaclab.sensors import ContactSensor  # type: ignore
from isaaclab.managers import RewardManager # type: ignore

from .locomotion_env_cfg import LocomotionEnvCfg
import legged_lab.tasks.direct_env.mdp as mdp


class LocomotionEnv(DirectRLEnv):
    cfg: LocomotionEnvCfg

    def __init__(self, cfg: LocomotionEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        # Joint position command (deviation from default joint positions)
        self._actions = torch.zeros(self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device)
        self._previous_actions = torch.zeros(
            self.num_envs,
            gym.spaces.flatdim(self.single_action_space),
            device=self.device)
        # X/Y linear velocity and yaw angular velocity commands
        self._commands = torch.zeros(self.num_envs, 3, device=self.device)
        # Get specific body indices
        self._torso_id, _ = self._contact_sensor.find_bodies("torso_link")
        # Critic obs history
        self.critic_obs_history = torch.zeros(
            self.num_envs, 10, 99,  # 10帧历史, 每帧99维
            device=self.device,
            dtype=torch.float
            )
        self.command_generator = mdp.UniformVelocityCommand(
            cfg=self.cfg.commands.base_velocity, 
            env=self)

        self._reward_manager = RewardManager(cfg.rewards, self)

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        # clone and replicate
        self.scene.clone_environments(copy_from_source=False)
        # we need to explicitly filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.command_generator.compute(dt=self.step_dt)
        self._actions = actions.clone()
        self._processed_actions = self.cfg.action_scale * self._actions + self._robot.data.default_joint_pos

    def _apply_action(self):
        self._robot.set_joint_position_target(self._processed_actions)

    def _get_observations(self) -> dict:
        self._previous_actions = self._actions.clone()
        self._commands = self.command_generator.command

        base_lin_vel = self._robot.data.root_lin_vel_b
        base_ang_vel = self._robot.data.root_ang_vel_b
        projected_gravity = self._robot.data.projected_gravity_b
        commands = self._commands
        joint_pos_rel = self._robot.data.joint_pos - self._robot.data.default_joint_pos
        joint_vel_rel = self._robot.data.joint_vel
        actions = self._actions

        obs_policy = torch.cat([
            base_ang_vel,
            projected_gravity,
            commands,
            joint_pos_rel,
            joint_vel_rel,
            actions,
        ], dim=-1)

        obs_critic_current = torch.cat([
            base_lin_vel,
            base_ang_vel,
            projected_gravity,
            commands,
            joint_pos_rel,
            joint_vel_rel,
            actions,
        ], dim=-1)

        # lab的历史？
        # self.critic_obs_history = torch.roll(self.critic_obs_history, shifts=-1, dims=1)
        # self.critic_obs_history[:, -1] = obs_critic_current  
        # obs_critic = self.critic_obs_history.reshape(self.num_envs, -1)

        observations = {
            "policy": obs_policy,   # shape: [N, 96]
            "critic": obs_critic_current    # shape: [N, 99*10 = 990]
        }
        return observations

    def _get_rewards(self) -> torch.Tensor:
        # use reward manager
        reward = self._reward_manager.compute(self.step_dt)
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = self._robot.data.root_pos_w[:, 2] < 0.2  # base_height < minimum_height
        # error
        # net_contact_forces = self._contact_sensor.data.net_forces_w_history
        # terminated = torch.any(torch.max(torch.norm(net_contact_forces[:, :, self._torso_id], dim=-1), dim=1)[0] > 1.0, dim=1)
        return terminated, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            # Spread out the resets to avoid spikes in training when many environments reset at a similar time
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        # Sample new commands
        self.command_generator.reset(env_ids)
        # Reset robot state
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        default_root_state = self._robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]
        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)
        # Logging
        extras = dict()
        self.extras["log"] = dict()
        reward_extras = self._reward_manager.reset(env_ids)
        self.extras["log"].update(reward_extras)
        extras = dict()
        # 计算最近N轮摔倒挂掉的机器人数量均值
        extras["Episode_Termination/base_contact"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        # 计算最近N轮机器人自然跑完数量均值
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        self.extras["log"].update(extras)
