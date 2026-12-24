"""Event terms of the locomotion env, besides the Isaac Lab ones.

The robot reset places the robot at the origin of its terrain tile with a random yaw, the legs close to their default
positions and the arm anywhere in its joint limits. The delay of the Pace actuators (actuators/pace_actuator.py) is
randomized here: the gains, joint friction and armature use the Isaac Lab events.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .utils import resolve_env_ids, t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_root_state_locomotion(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """Default root state at the env origin, with a random yaw and zero velocity."""
    asset = env.scene[asset_cfg.name]
    ids = resolve_env_ids(env, env_ids)
    root_pose = t(asset.data.default_root_pose)[ids].clone()
    root_vel = t(asset.data.default_root_vel)[ids].clone()
    root_pose[:, :3] += env.scene.env_origins[ids]
    root_pose[:, 3:7] = math_utils.random_yaw_orientation(len(ids), device=env.device)
    asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
    asset.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=ids)


def reset_legs_and_arm_joints(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    leg_cfg: SceneEntityCfg,
    arm_cfg: SceneEntityCfg,
    leg_position_range: tuple[float, float],
    arm_position_range: tuple[float, float],
):
    """Default joint positions plus a uniform offset, different for the legs and for the arm, with the default
    velocities. The arm joints are clamped to their limits. The other joints (gripper) get the default state."""
    asset = env.scene[leg_cfg.name]
    ids = resolve_env_ids(env, env_ids)
    joint_pos = t(asset.data.default_joint_pos)[ids].clone()
    joint_vel = t(asset.data.default_joint_vel)[ids].clone()

    legs, arm = leg_cfg.joint_ids, arm_cfg.joint_ids
    joint_pos[:, legs] += torch.empty_like(joint_pos[:, legs]).uniform_(*leg_position_range)
    arm_pos = joint_pos[:, arm] + torch.empty_like(joint_pos[:, arm]).uniform_(*arm_position_range)
    arm_limits = t(asset.data.joint_pos_limits)[ids][:, arm]
    joint_pos[:, arm] = torch.clamp(arm_pos, arm_limits[..., 0], arm_limits[..., 1])
    asset.write_joint_state_to_sim_index(position=joint_pos, velocity=joint_vel, env_ids=ids)


def randomize_pace_actuator_delay(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    min_delay: int = 0,
    max_delay: int | None = None,
):
    """Delay of the Pace actuators (actuators/pace_actuator.py), an integer number of physics steps in
    [min_delay, max_delay] sampled per env. max_delay None: the largest max_delay of the actuator cfgs of the asset.
    The Pace actuators do not resample their delay at reset by themselves."""
    if min_delay < 0:
        raise ValueError(f"min_delay must be >= 0, got {min_delay}.")
    asset = env.scene[asset_cfg.name]
    if max_delay is None:
        max_delay = max(
            [int(getattr(actuator.cfg, "max_delay", 0) or 0) for actuator in asset.actuators.values()], default=0
        )
    if max_delay < min_delay:
        raise ValueError(f"max_delay must be >= min_delay, got [{min_delay}, {max_delay}].")

    env_ids = resolve_env_ids(env, env_ids)
    if len(env_ids) == 0:
        return
    delays = torch.randint(min_delay, max_delay + 1, (len(env_ids),), dtype=torch.int, device=asset.device)
    for actuator in asset.actuators.values():
        if hasattr(actuator, "update_time_lags"):
            actuator.update_time_lags(delays, env_ids)
