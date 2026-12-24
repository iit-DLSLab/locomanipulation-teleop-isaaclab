"""Command terms of the locomotion env: base velocity, base pose, gait (clock of the legs) and arm trajectory.

Command logic:
- base velocity: uniform in its ranges at reset and again 300 steps before the time out, then a stop for the last 150
  steps; the first ``num_standing_envs`` envs always stand;
- base pose: pitch, height offset and (optionally) roll, sampled 100 steps before the time out, during the stop, and
  kept through the next episode, so it is also tracked while walking;
- gait: phase of each leg, advanced at a step frequency that ramps with the commanded speed and held at the phase
  offset while standing. The command is the clock [sin(2 pi phase), cos(2 pi phase)] of the four legs;
- arm trajectory: linear joint space trajectories to random targets, sent to the arm actuators. The policy observes the
  measured arm joint positions, not this command.

The command manager updates the terms in the order of the cfg: base_velocity must come before gait.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from .utils import resolve_env_ids, t

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# The commands are resampled by the episode schedule, never by the time-based resampling of the command manager
NO_TIME_RESAMPLING = (1.0e9, 1.0e9)


def sample_uniform(ranges: Sequence[tuple[float, float]], num: int, device: str) -> torch.Tensor:
    """(num, len(ranges)) samples, each column uniform in its (low, high) range."""
    low, high = torch.tensor(ranges, dtype=torch.float, device=device).unbind(dim=1)
    return low + torch.rand(num, len(ranges), device=device) * (high - low)


class LocomotionVelocityCommand(CommandTerm):
    """Base velocity command (vx, vy, yaw rate) in the base frame, see the module docstring.

    It also accumulates the episode tracking error used by the terrain curriculum and logs it at reset
    (``Metrics/base_velocity/lin_vel_l1_error_percent``).
    """

    cfg: LocomotionVelocityCommandCfg

    def __init__(self, cfg: LocomotionVelocityCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.standing_envs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.num_envs > cfg.num_standing_envs:
            self.standing_envs[: cfg.num_standing_envs] = True

        # Episode sums of the tracking error. Accumulating the L1 error and the command magnitude gives a stable
        # episode-level percentage even when the commands are small
        self.lin_vel_l1_error_sum = torch.zeros(self.num_envs, device=self.device)
        self.lin_vel_command_l1_sum = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return (
            "LocomotionVelocityCommand:\n"
            f"\tRanges: vx {self.cfg.lin_vel_x_range}, vy {self.cfg.lin_vel_y_range}, wz {self.cfg.ang_vel_z_range}\n"
            f"\tStanding envs: {int(self.standing_envs.sum())}"
        )

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    # Episode metrics (read by the terrain curriculum before the reset of the command) -------------------------------

    def has_linear_commands(self, env_ids: torch.Tensor) -> torch.Tensor:
        return self.lin_vel_command_l1_sum[env_ids] > 0.0

    def lin_vel_l1_error_percent(self, env_ids: torch.Tensor) -> torch.Tensor:
        return 100.0 * self.lin_vel_l1_error_sum[env_ids] / torch.clamp(self.lin_vel_command_l1_sum[env_ids], min=1.0e-6)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = resolve_env_ids(self._env, env_ids)
        has_linear = self.has_linear_commands(ids)
        extras = {
            "lin_vel_l1_error_percent": (
                torch.sum(self.lin_vel_l1_error_percent(ids) * has_linear) / torch.clamp(has_linear.sum(), min=1)
            ).item(),
        }
        self.lin_vel_l1_error_sum[ids] = 0.0
        self.lin_vel_command_l1_sum[ids] = 0.0
        extras.update(super().reset(env_ids))
        return extras

    # Implementation ---------------------------------------------------------------------------------------------------

    def _sample(self, num: int) -> torch.Tensor:
        return sample_uniform(
            (self.cfg.lin_vel_x_range, self.cfg.lin_vel_y_range, self.cfg.ang_vel_z_range), num, self.device
        )

    def _update_metrics(self):
        lin_vel_b = t(self.robot.data.root_lin_vel_b)
        lin_vel_command_l1 = torch.sum(torch.abs(self.vel_command_b[:, :2]), dim=1)
        tracks_linear_command = lin_vel_command_l1 > 0.01
        lin_vel_l1_error = torch.sum(torch.abs(self.vel_command_b[:, :2] - lin_vel_b[:, :2]), dim=1)
        self.lin_vel_l1_error_sum += lin_vel_l1_error * tracks_linear_command
        self.lin_vel_command_l1_sum += lin_vel_command_l1 * tracks_linear_command

    def _resample_command(self, env_ids: Sequence[int]):
        ids = resolve_env_ids(self._env, env_ids)
        self.vel_command_b[ids] = self._sample(len(ids))
        self.vel_command_b[self.standing_envs] = 0.0

    def _update_command(self):
        episode_length = self._env.episode_length_buf
        max_episode_length = self._env.max_episode_length
        resample_ids = (episode_length == max_episode_length - 300).nonzero(as_tuple=False).squeeze(-1)
        if resample_ids.numel() > 0:
            self.vel_command_b[resample_ids] = self._sample(resample_ids.numel())
        self.vel_command_b[episode_length >= max_episode_length - 150] = 0.0
        self.vel_command_b[self.standing_envs] = 0.0


@configclass
class LocomotionVelocityCommandCfg(CommandTermCfg):
    """Configuration of :class:`LocomotionVelocityCommand`. Each command is sampled uniformly in its (low, high)."""

    class_type: type = LocomotionVelocityCommand
    resampling_time_range: tuple[float, float] = NO_TIME_RESAMPLING

    asset_name: str = "robot"

    lin_vel_x_range: tuple[float, float] = MISSING
    """[m/s]"""
    lin_vel_y_range: tuple[float, float] = MISSING
    """[m/s]"""
    ang_vel_z_range: tuple[float, float] = MISSING
    """[rad/s]"""

    num_standing_envs: int = 500
    """The first num_standing_envs envs always get a zero velocity command."""


class BasePoseCommand(CommandTerm):
    """Base pose command: pitch, height offset (from the desired base height) and roll (only with a roll_range).

    See the module docstring for its schedule: it is not resampled at reset, and it is zero until the first sample.
    """

    cfg: BasePoseCommandCfg

    def __init__(self, cfg: BasePoseCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.ranges = [cfg.pitch_range, cfg.height_range]
        if cfg.roll_range is not None:
            self.ranges.append(cfg.roll_range)
        self.pose_command = torch.zeros(self.num_envs, len(self.ranges), device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.pose_command

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        pass  # kept across the resets

    def _update_command(self):
        resample = self._env.episode_length_buf == self._env.max_episode_length - 100
        resample_ids = resample.nonzero(as_tuple=False).squeeze(-1)
        if resample_ids.numel() > 0:
            self.pose_command[resample_ids] = sample_uniform(self.ranges, resample_ids.numel(), self.device)


@configclass
class BasePoseCommandCfg(CommandTermCfg):
    """Configuration of :class:`BasePoseCommand`. The command is (pitch, height offset[, roll])."""

    class_type: type = BasePoseCommand
    resampling_time_range: tuple[float, float] = NO_TIME_RESAMPLING

    pitch_range: tuple[float, float] = (-0.3, 0.3)
    """[rad]"""
    height_range: tuple[float, float] = (-0.1, 0.05)
    """[m] around the desired base height."""
    roll_range: tuple[float, float] | None = None
    """[rad], None: no roll command (the base roll is kept at zero)."""


class GaitCommand(CommandTerm):
    """Desired gait: phase of each leg in [0, 1), in stance while phase < duty factor.

    The command is the clock of the legs, [sin(2 pi phase) FL..RR, cos(2 pi phase) FL..RR], continuous at the wrap.
    """

    cfg: GaitCommandCfg

    def __init__(self, cfg: GaitCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.phase_offset = torch.tensor(cfg.phase_offset, device=self.device).repeat(self.num_envs, 1) % 1.0
        self.phase = self.phase_offset.clone()
        self.step_freq = torch.full((self.num_envs, 1), cfg.step_freq, device=self.device)
        self.duty_factor = torch.tensor(cfg.duty_factor, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat((torch.sin(2.0 * math.pi * self.phase), torch.cos(2.0 * math.pi * self.phase)), dim=1)

    @property
    def in_stance(self) -> torch.Tensor:
        """Desired contact of each leg."""
        return self.phase < self.duty_factor

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids: Sequence[int]):
        ids = resolve_env_ids(self._env, env_ids)
        self.phase[ids] = self.phase_offset[ids]

    def _update_command(self):
        velocity = self._env.command_manager.get_command(self.cfg.velocity_command_name)
        # Step frequency: step_freq below step_freq_vel_norm_low, step_freq_max above step_freq_vel_norm_high
        cmd_lin_vel_xy_norm = torch.norm(velocity[:, :2], dim=1, keepdim=True)
        ramp = (cmd_lin_vel_xy_norm - self.cfg.step_freq_vel_norm_low) / (
            self.cfg.step_freq_vel_norm_high - self.cfg.step_freq_vel_norm_low
        )
        ramp = torch.clamp(ramp, 0.0, 1.0)
        self.step_freq = self.cfg.step_freq + ramp * (self.cfg.step_freq_max - self.cfg.step_freq)

        self.phase = (self.phase + self._env.step_dt * self.step_freq) % 1.0
        # While standing the phase is held at the offset, so walking always starts from the same point of the cycle
        should_move = torch.norm(velocity[:, :3], dim=1) > 0.01
        self.phase = torch.where(should_move.unsqueeze(1), self.phase, self.phase_offset)


@configclass
class GaitCommandCfg(CommandTermCfg):
    """Configuration of :class:`GaitCommand`. Defaults: trot."""

    class_type: type = GaitCommand
    resampling_time_range: tuple[float, float] = NO_TIME_RESAMPLING

    velocity_command_name: str = "base_velocity"
    step_freq: float = 1.4
    """[Hz] at (and below) step_freq_vel_norm_low."""
    step_freq_max: float = 2.0
    """[Hz] at (and above) step_freq_vel_norm_high."""
    step_freq_vel_norm_low: float = 0.0
    step_freq_vel_norm_high: float = 0.6
    duty_factor: float = 0.65
    phase_offset: list[float] = [0.0, 0.5, 0.5, 0.0]
    """FL, FR, RL, RR."""


class ArmTrajectoryCommand(CommandTerm):
    """Joint position targets of the arm, along linear trajectories to random targets in the joint limits.

    Each env has its own trajectory: a new one, from the current command to a new target, starts at reset (from the
    measured joint positions) and every ``update_interval_range_s``, even if the previous target is not reached yet.
    The term writes the targets to the robot: the arm is not in the action space of the locomotion policy.
    """

    cfg: ArmTrajectoryCommandCfg

    def __init__(self, cfg: ArmTrajectoryCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.joint_ids, _ = self.robot.find_joints(cfg.joint_names, preserve_order=True)
        self.joint_pos_command = torch.zeros(self.num_envs, len(self.joint_ids), device=self.device)
        self.start_pos = torch.zeros_like(self.joint_pos_command)
        self.target_pos = torch.zeros_like(self.joint_pos_command)
        self.elapsed_s = torch.zeros(self.num_envs, device=self.device)
        self.duration_s = torch.ones(self.num_envs, device=self.device)
        self.update_interval_s = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.joint_pos_command

    def _update_metrics(self):
        pass

    def _sample_trajectory(self, ids: torch.Tensor):
        self.start_pos[ids] = self.joint_pos_command[ids]
        limits = t(self.robot.data.joint_pos_limits)[ids][:, self.joint_ids]
        self.target_pos[ids] = limits[..., 0] + torch.rand_like(limits[..., 0]) * (limits[..., 1] - limits[..., 0])
        self.duration_s[ids] = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.duration_range_s)
        self.update_interval_s[ids] = torch.empty(len(ids), device=self.device).uniform_(
            *self.cfg.update_interval_range_s
        )
        self.elapsed_s[ids] = 0.0

    def _write_targets(self):
        self.robot.set_joint_position_target_index(target=self.joint_pos_command, joint_ids=self.joint_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        # The reset events have already placed the arm
        ids = resolve_env_ids(self._env, env_ids)
        self.joint_pos_command[ids] = t(self.robot.data.joint_pos)[ids][:, self.joint_ids]
        self._sample_trajectory(ids)
        self._write_targets()

    def _update_command(self):
        self.elapsed_s += self._env.step_dt
        interpolation = torch.clamp(self.elapsed_s / self.duration_s, min=0.0, max=1.0).unsqueeze(1)
        self.joint_pos_command[:] = torch.lerp(self.start_pos, self.target_pos, interpolation)
        ids = (self.elapsed_s >= self.update_interval_s).nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() > 0:
            self._sample_trajectory(ids)
        self._write_targets()


@configclass
class ArmTrajectoryCommandCfg(CommandTermCfg):
    """Configuration of :class:`ArmTrajectoryCommand`."""

    class_type: type = ArmTrajectoryCommand
    resampling_time_range: tuple[float, float] = NO_TIME_RESAMPLING

    asset_name: str = "robot"
    joint_names: list[str] = MISSING

    duration_range_s: tuple[float, float] = (2.5, 5.0)
    """Duration of the linear trajectory to a target."""
    update_interval_range_s: tuple[float, float] = (2.0, 4.0)
    """Time after which a new target is sampled."""
