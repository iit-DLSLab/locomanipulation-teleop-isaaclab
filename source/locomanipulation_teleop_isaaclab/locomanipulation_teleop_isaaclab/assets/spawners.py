"""Spawn functions of the quadrupeds with the Piper arm."""

from __future__ import annotations

from pxr import Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file

# Rigid bodies of the Piper arm
ARM_BODY_NAMES = tuple(f"link{i}" for i in range(1, 9))


@sim_utils.clone
def spawn_robot_without_arm_collisions(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the robot USD and disable the Piper colliders: the arm must not touch the terrain nor the quadruped.

    A physics:filteredPairs relationship towards the terrain crashes PhysX on mesh terrains and is dropped by Newton,
    so the colliders are disabled instead (this also removes the self-collisions of the arm). They are disabled on the
    prototype, which isaaclab.sim.clone then copies to all the envs.
    """
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)

    # bodies may be nested (e.g. Robot/Geometry/base/link1/...), so look them up by name
    rigid_bodies = {
        child.GetName(): child for child in Usd.PrimRange(prim) if child.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    for body_name in ARM_BODY_NAMES:
        if body_name not in rigid_bodies:
            raise RuntimeError(
                f"Cannot disable arm collisions: rigid body '{body_name}' not found under '{prim.GetPath()}'."
            )
        for child in Usd.PrimRange(rigid_bodies[body_name]):
            if child.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Set(False)
    return prim
