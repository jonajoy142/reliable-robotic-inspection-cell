"""Dynamic object state queries, contact inspection, and scenario setup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import mujoco
import numpy as np

from manipulation.config import ObjectSpec


@dataclass(frozen=True)
class ObjectPose:
    """World-frame pose and linear velocity of a dynamic simulation object."""

    name: str
    position_m: np.ndarray
    quaternion_wxyz: np.ndarray
    linear_velocity_m_s: np.ndarray
    speed_m_s: float


@dataclass(frozen=True)
class ObjectContactSummary:
    """Active MuJoCo contacts involving a target object."""

    left_finger_contact: bool
    right_finger_contact: bool
    support_contact: bool
    left_normal_force_n: float
    right_normal_force_n: float
    contacted_geoms: tuple[str, ...]


class ObjectManager:
    """Manages queries and initial scene placement for dynamic table objects."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        objects: Mapping[str, ObjectSpec],
        finger_pad_geoms: tuple[str, str] = ("left_finger_pad", "right_finger_pad"),
        support_geom: str = "table_top",
    ) -> None:
        self.model = model
        self.data = data
        self.specs = dict(objects)
        self.left_pad_name = finger_pad_geoms[0]
        self.right_pad_name = finger_pad_geoms[1]
        self.support_geom = support_geom

        self._body_ids: dict[str, int] = {}
        self._geom_ids: dict[str, int] = {}
        self._qpos_adrs: dict[str, int] = {}
        self._dof_adrs: dict[str, int] = {}

        for name, spec in self.specs.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.body_name)
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spec.geom_name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, spec.joint_name)
            if bid == -1 or gid == -1 or jid == -1:
                raise ValueError(
                    f"Object '{name}' entity missing in XML "
                    f"(body={bid}, geom={gid}, joint={jid})"
                )
            self._body_ids[name] = bid
            self._geom_ids[name] = gid
            self._qpos_adrs[name] = int(model.jnt_qposadr[jid])
            self._dof_adrs[name] = int(model.jnt_dofadr[jid])

    def _require_object(self, name: str) -> ObjectSpec:
        if name not in self.specs:
            raise KeyError(f"Unknown object '{name}'; available: {sorted(self.specs)}")
        return self.specs[name]

    def get_spec(self, name: str) -> ObjectSpec:
        """Return ``ObjectSpec`` metadata for ``name``."""
        return self._require_object(name)

    def get_pose(self, name: str) -> ObjectPose:
        """Read world position, orientation quaternion, and linear speed."""
        self._require_object(name)
        bid = self._body_ids[name]
        dof = self._dof_adrs[name]
        pos = np.asarray(self.data.xpos[bid], dtype=float).copy()
        quat = np.asarray(self.data.xquat[bid], dtype=float).copy()
        # First 3 DOFs of a MuJoCo freejoint are world-frame linear velocity.
        vel = np.asarray(self.data.qvel[dof : dof + 3], dtype=float).copy()
        speed = float(np.linalg.norm(vel))
        return ObjectPose(
            name=name,
            position_m=pos,
            quaternion_wxyz=quat,
            linear_velocity_m_s=vel,
            speed_m_s=speed,
        )

    def set_initial_pose(
        self,
        name: str,
        position_xyz: Sequence[float],
        quaternion_wxyz: Sequence[float] | None = None,
    ) -> None:
        """Set initial freejoint pose for scenario setup (never used for grasping)."""
        self._require_object(name)
        pos = np.asarray(position_xyz, dtype=float)
        if pos.shape != (3,):
            raise ValueError(f"Expected 3D position, got shape {pos.shape}")
        quat = (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            if quaternion_wxyz is None
            else np.asarray(quaternion_wxyz, dtype=float)
        )
        if quat.shape != (4,):
            raise ValueError(f"Expected 4D quaternion, got shape {quat.shape}")

        q_adr = self._qpos_adrs[name]
        d_adr = self._dof_adrs[name]
        self.data.qpos[q_adr : q_adr + 3] = pos
        self.data.qpos[q_adr + 3 : q_adr + 7] = quat
        self.data.qvel[d_adr : d_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_contacts(self, name: str, max_dist_m: float = 0.001) -> ObjectContactSummary:
        """Inspect active MuJoCo contacts and normal forces involving ``name``."""
        spec = self._require_object(name)
        obj_geom_id = self._geom_ids[name]
        left_hit = False
        right_hit = False
        support_hit = False
        left_force = 0.0
        right_force = 0.0
        other_names: list[str] = []
        wrench = np.zeros(6, dtype=float)

        for idx in range(self.data.ncon):
            contact = self.data.contact[idx]
            if contact.dist > max_dist_m:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if obj_geom_id not in (g1, g2):
                continue

            other_id = g2 if g1 == obj_geom_id else g1
            other_name = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other_id)
                or f"geom_{other_id}"
            )
            other_names.append(other_name)

            mujoco.mj_contactForce(self.model, self.data, idx, wrench)
            normal_force = max(0.0, float(wrench[0]))

            if other_name == self.left_pad_name:
                left_hit = True
                left_force += normal_force
            elif other_name == self.right_pad_name:
                right_hit = True
                right_force += normal_force
            elif other_name == self.support_geom:
                support_hit = True

        return ObjectContactSummary(
            left_finger_contact=left_hit,
            right_finger_contact=right_hit,
            support_contact=support_hit,
            left_normal_force_n=left_force,
            right_normal_force_n=right_force,
            contacted_geoms=tuple(sorted(set(other_names))),
        )
