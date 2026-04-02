# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import SceneEntityCfg            # type: ignore
from isaaclab.utils import configclass                  # type: ignore
from isaaclab.managers import RewardTermCfg as RewTerm  # type: ignore

import legged_lab.tasks.manager_env.mdp as mdp
from .rough_env_cfg import G1RoughEnvCfg


@configclass
class G1FlatRewardsCfg:
    """Reward terms for the MDP."""

    """
    General.
    """
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    """
    Root penalties.
    """
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.25)
    torso_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2, 
        weight=-5.0, 
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*torso.*")}
    )
    energy = RewTerm(func=mdp.energy, weight=-1e-4)
    
    """
    Velocity-tracking rewards.
    """
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_world_exp, 
        weight=1.0, 
        params={"command_name": "base_velocity", "std": 0.5}
    )

    """
    Position-tracking rewards.
    """
    track_height_exp = RewTerm(
        func=mdp.base_height_l2, 
        weight=-1, 
        params={"target_height": 0.78}
    )

    """
    Feet rewards.
    """
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    feet_force = RewTerm(
        func=mdp.feet_force,
        weight=-3e-3,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"),
            "threshold": 500,
            "max_reward": 200,
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*ankle_roll.*"]), "threshold": 0.2},
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*ankle_roll.*"])},
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.15,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"), "command_name": "base_velocity", "threshold": 0.4})
    
    """
    Joint penalties.
    """
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-2.0,
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg(
                "robot", 
                joint_names=[
                    ".*_hip_yaw_joint", 
                    ".*_hip_roll_joint",
                    ".*_shoulder_pitch.*", 
                    ".*_elbow.*"
                ]
            )
        },
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*waist.*",
                    ".*_shoulder_roll_joint",
                    ".*_shoulder_yaw_joint",
                    ".*_wrist.*"
                ]
            )
        },
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg(
                "robot", 
                joint_names=[
                    ".*_hip_pitch.*", 
                    ".*_knee.*", 
                    ".*_ankle.*"
                ]
            )
        },
    )
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)

    """
    Action penalties.
    """
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)

    """
    Contact sensor.
    """
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("contact_forces", body_names="(?!.*ankle.*).*")},
    )
    fly = RewTerm(
        func=mdp.fly,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll.*"), "threshold": 1.0},
    )

@configclass
class G1FlatEnvCfg(G1RoughEnvCfg):

    # reward settings
    rewards: G1FlatRewardsCfg = G1FlatRewardsCfg()

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # no height scan
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None

        # Commands
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 2.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

class G1FlatEnvCfg_PLAY(G1FlatEnvCfg):
    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 128
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing
        self.events.base_external_force_torque = None
        self.events.push_robot = None
