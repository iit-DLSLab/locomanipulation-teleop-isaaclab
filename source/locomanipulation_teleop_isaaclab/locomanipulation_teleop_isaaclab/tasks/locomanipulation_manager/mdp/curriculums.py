"""Terrain curriculum of the rough envs, from the velocity tracking error of the episode.

The curriculum manager runs the term at every reset before the reset events, so the term reads the errors of the
episodes that just ended and sets the env origins of the next ones. It needs the terrain generated as a curriculum
(rows = levels, cols = types): the env cfg sets terrain_generator.curriculum when the term is active.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

from .utils import resolve_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class terrain_curriculum(ManagerTermBase):
    """One level up when the linear velocity L1 error of the episode is below velocity_move_up_error_percent [%] of the
    commands, one down when it is above velocity_move_down_error_percent."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.terrain = env.scene.terrain
        generator_cfg = self.terrain.cfg.terrain_generator
        if generator_cfg is None or not generator_cfg.curriculum:
            raise ValueError("The terrain curriculum needs a terrain generator with curriculum=True")

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        command_name: str = "base_velocity",
        velocity_move_up_error_percent: float = 20.0,
        velocity_move_down_error_percent: float = 50.0,
    ) -> dict[str, float]:
        ids = resolve_env_ids(env, env_ids)
        command = env.command_manager.get_term(command_name)
        has_linear = command.has_linear_commands(ids)
        lin_vel_error_percent = command.lin_vel_l1_error_percent(ids)
        move_up = has_linear & (lin_vel_error_percent < velocity_move_up_error_percent)
        move_down = has_linear & (lin_vel_error_percent > velocity_move_down_error_percent)
        self.terrain.update_env_origins(ids, move_up, move_down)
        return {"terrain_levels": torch.mean(self.terrain.terrain_levels.float()).item()}
