"""Collision and contact inspection using MuJoCo contact buffers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import mujoco
import numpy as np

from manipulation.config import CollisionConfig
from manipulation.kinematics import ForwardKinematics


@dataclass(frozen=True)
class ContactPair:
    """Single active MuJoCo contact pair with signed distance and classification."""

    geom1: str
    geom2: str
    distance_m: float
    category: str


@dataclass(frozen=True)
class CollisionReport:
    """Structured collision assessment for a robot configuration or simulation state."""

    is_collision_free: bool
    has_robot_table_collision: bool
    has_self_collision: bool
    robot_table_collisions: tuple[ContactPair, ...]
    self_collisions: tuple[ContactPair, ...]
    other_contacts: tuple[ContactPair, ...]
    summary: str


def _capsule_box_signed_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    box_pos: np.ndarray,
    box_mat: np.ndarray,
    box_half: np.ndarray,
) -> float:
    """Exact signed distance between a 3D capsule and an oriented box.

    Used as a geometric cross-check for capsule-vs-thin-box piercing cases
    where both capsule endpoints protrude outside opposite box faces and
    MuJoCo's narrowphase contact buffer may omit a contact.
    """
    a = box_mat.T @ (p0 - box_pos)
    b = box_mat.T @ (p1 - box_pos)
    d = b - a
    ts = [0.0, 1.0]
    for axis_idx in range(3):
        if abs(d[axis_idx]) > 1e-12:
            for bound in (-box_half[axis_idx], box_half[axis_idx]):
                t = (bound - a[axis_idx]) / d[axis_idx]
                if 0.0 < t < 1.0:
                    ts.append(float(t))
    ts = sorted(set(ts))

    min_dist_sq = float("inf")
    for t0, t1 in zip(ts[:-1], ts[1:]):
        tm = 0.5 * (t0 + t1)
        pm = a + tm * d
        active = [i for i in range(3) if abs(pm[i]) > box_half[i]]
        if not active:
            return -float(radius)
        quad_a = sum(d[i] * d[i] for i in active)
        quad_b = 2.0 * sum(
            (a[i] - float(np.sign(pm[i])) * box_half[i]) * d[i] for i in active
        )
        candidates = [t0, t1]
        if quad_a > 1e-12:
            t_star = min(max(-quad_b / (2.0 * quad_a), t0), t1)
            candidates.append(t_star)
        for tc in candidates:
            pc = a + tc * d
            excess = np.maximum(np.abs(pc) - box_half, 0.0)
            min_dist_sq = min(min_dist_sq, float(np.dot(excess, excess)))
    return math.sqrt(min_dist_sq) - float(radius)


class CollisionChecker:
    """Evaluates robot-table, self, and environment contacts from MuJoCo data."""

    def __init__(
        self,
        model: mujoco.MjModel,
        robot_geoms: Sequence[str] | frozenset[str] = (
            "base_visual",
            "upper_arm_link",
            "forearm_link",
            "gripper_palm",
            "left_finger_pad",
            "right_finger_pad",
        ),
        table_geoms: Sequence[str] | frozenset[str] = (
            "table_top",
            "table_leg_fl",
            "table_leg_fr",
            "table_leg_bl",
            "table_leg_br",
        ),
        contact_distance_threshold_m: float = 0.0,
        excluded_pairs: Sequence[str] = (),
        kinematics: ForwardKinematics | None = None,
        finger_pad_geoms: Sequence[str] = ("left_finger_pad", "right_finger_pad"),
    ) -> None:
        self.model = model
        self.robot_geoms = frozenset(robot_geoms)
        self.table_geoms = frozenset(table_geoms)
        self.finger_pad_pair = frozenset(finger_pad_geoms)
        self.contact_distance_threshold_m = float(contact_distance_threshold_m)
        self.excluded_pairs = tuple(excluded_pairs)
        self.kinematics = kinematics or ForwardKinematics(model)
        self._scratch_data = mujoco.MjData(model)

        self._robot_capsule_ids = self._resolve_geom_ids(
            self.robot_geoms, mujoco.mjtGeom.mjGEOM_CAPSULE
        )
        self._table_box_ids = self._resolve_geom_ids(
            self.table_geoms, mujoco.mjtGeom.mjGEOM_BOX
        )
        self._robot_all_ids = tuple(
            (name, gid)
            for name in sorted(self.robot_geoms)
            if (gid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)) != -1
        )
        self._table_all_ids = tuple(
            (name, gid)
            for name in sorted(self.table_geoms)
            if (gid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)) != -1
        )
        finger_adrs: list[int] = []
        for jname in ("left_finger_joint", "right_finger_joint"):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid != -1:
                finger_adrs.append(int(self.model.jnt_qposadr[jid]))
        self._finger_qpos_adrs = tuple(finger_adrs)

    def _resolve_geom_ids(
        self, names: frozenset[str], geom_type: int
    ) -> tuple[tuple[str, int], ...]:
        resolved: list[tuple[str, int]] = []
        for name in sorted(names):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid != -1 and int(self.model.geom_type[gid]) == int(geom_type):
                resolved.append((name, gid))
        return tuple(resolved)

    @classmethod
    def from_config(
        cls,
        model: mujoco.MjModel,
        config: CollisionConfig,
        kinematics: ForwardKinematics | None = None,
    ) -> CollisionChecker:
        """Create a ``CollisionChecker`` from ``CollisionConfig``."""
        return cls(
            model=model,
            robot_geoms=config.robot_geoms,
            table_geoms=config.table_geoms,
            contact_distance_threshold_m=config.contact_distance_threshold_m,
            excluded_pairs=config.excluded_pairs,
            kinematics=kinematics,
        )

    def _geom_name(self, geom_id: int) -> str:
        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        return name if name else f"unnamed_geom_{geom_id}"

    def _classify_pair(
        self,
        geom1: str,
        geom2: str,
        obstacle_geoms: frozenset[str] = frozenset(),
        carried_geom: str | None = None,
    ) -> str:
        if frozenset((geom1, geom2)) == self.finger_pad_pair:
            return "gripper_closure"
        if (geom1 in self.robot_geoms and geom2 in self.table_geoms) or (
            geom2 in self.robot_geoms and geom1 in self.table_geoms
        ):
            return "robot_table"
        if geom1 in self.robot_geoms and geom2 in self.robot_geoms:
            return "robot_self"
        if obstacle_geoms and (
            (geom1 in self.robot_geoms and geom2 in obstacle_geoms)
            or (geom2 in self.robot_geoms and geom1 in obstacle_geoms)
        ):
            return "robot_obstacle"
        if carried_geom is not None and (
            (geom1 == carried_geom and (geom2 in obstacle_geoms or geom2 in self.table_geoms))
            or (geom2 == carried_geom and (geom1 in obstacle_geoms or geom1 in self.table_geoms))
        ):
            return "carried_collision"
        if "ground" in (geom1, geom2):
            return "environment"
        return "other"

    def check_state(
        self,
        data: mujoco.MjData,
        run_forward: bool = False,
        min_clearance_m: float = 0.0,
        obstacle_geoms: frozenset[str] | Sequence[str] = (),
        carried_geom: str | None = None,
    ) -> CollisionReport:
        """Inspect contacts in ``data`` and return a structured ``CollisionReport``."""
        if run_forward:
            mujoco.mj_forward(self.model, data)

        effective_thresh = max(self.contact_distance_threshold_m, float(min_clearance_m))
        obs_set = frozenset(obstacle_geoms)
        robot_table: list[ContactPair] = []
        self_cols: list[ContactPair] = []
        others: list[ContactPair] = []
        seen_table_pairs: set[frozenset[str]] = set()
        seen_dynamic_pairs: set[frozenset[str]] = set()

        for idx in range(data.ncon):
            contact = data.contact[idx]
            dist = float(contact.dist)
            geom1 = self._geom_name(int(contact.geom1))
            geom2 = self._geom_name(int(contact.geom2))
            category = self._classify_pair(geom1, geom2, obs_set, carried_geom)
            # Carried part rests cleanly just above table_top; only penetration counts on table_top.
            if (
                category == "carried_collision"
                and "table_top" in (geom1, geom2)
                and dist > self.contact_distance_threshold_m
            ):
                continue
            if dist > effective_thresh:
                continue

            pair = ContactPair(
                geom1=geom1,
                geom2=geom2,
                distance_m=dist,
                category=category,
            )

            if category in ("robot_table", "robot_obstacle", "carried_collision"):
                robot_table.append(pair)
                seen_table_pairs.add(frozenset((geom1, geom2)))
                if category in ("robot_obstacle", "carried_collision"):
                    seen_dynamic_pairs.add(frozenset((geom1, geom2)))
            elif category == "robot_self":
                self_cols.append(pair)
            else:
                others.append(pair)

        # Cross-check robot capsules against table boxes in case a capsule spans
        # completely through a thin box without triggering MuJoCo's narrowphase.
        for cap_name, cap_id in self._robot_capsule_ids:
            cap_mat = data.geom_xmat[cap_id].reshape(3, 3)
            cap_axis = cap_mat[:, 2]
            half_len = float(self.model.geom_size[cap_id, 1])
            radius = float(self.model.geom_size[cap_id, 0])
            p0 = data.geom_xpos[cap_id] - half_len * cap_axis
            p1 = data.geom_xpos[cap_id] + half_len * cap_axis

            for box_name, box_id in self._table_box_ids:
                pair_key = frozenset((cap_name, box_name))
                if pair_key in seen_table_pairs:
                    continue
                signed_dist = _capsule_box_signed_distance(
                    p0=p0,
                    p1=p1,
                    radius=radius,
                    box_pos=data.geom_xpos[box_id],
                    box_mat=data.geom_xmat[box_id].reshape(3, 3),
                    box_half=self.model.geom_size[box_id],
                )
                if signed_dist <= effective_thresh:
                    seen_table_pairs.add(pair_key)
                    robot_table.append(
                        ContactPair(
                            geom1=cap_name,
                            geom2=box_name,
                            distance_m=signed_dist,
                            category="robot_table",
                        )
                    )

        # When a planning clearance margin (> 0) is requested, also measure exact signed
        # separation between non-colliding robot and table/bin geoms (e.g. finger pads vs walls).
        if effective_thresh > 0.0:
            dist_cutoff = effective_thresh + 0.01
            for r_name, r_id in self._robot_all_ids:
                for t_name, t_id in self._table_all_ids:
                    pair_key = frozenset((r_name, t_name))
                    if pair_key in seen_table_pairs:
                        continue
                    dist = float(
                        mujoco.mj_geomDistance(self.model, data, r_id, t_id, dist_cutoff, None)
                    )
                    if dist <= effective_thresh:
                        seen_table_pairs.add(pair_key)
                        robot_table.append(
                            ContactPair(
                                geom1=r_name,
                                geom2=t_name,
                                distance_m=dist,
                                category="robot_table",
                            )
                        )

        # Cross-check dynamic obstacle & held-part separation when requested.
        if obs_set or carried_geom is not None:
            dist_cutoff = max(0.01, effective_thresh + 0.01)
            obs_ids = [
                (name, gid)
                for name in sorted(obs_set)
                if (gid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)) != -1
            ]
            for r_name, r_id in self._robot_all_ids:
                for o_name, o_id in obs_ids:
                    pair_key = frozenset((r_name, o_name))
                    if pair_key in seen_dynamic_pairs:
                        continue
                    dist = float(mujoco.mj_geomDistance(self.model, data, r_id, o_id, dist_cutoff, None))
                    if dist <= effective_thresh:
                        seen_dynamic_pairs.add(pair_key)
                        robot_table.append(
                            ContactPair(
                                geom1=r_name,
                                geom2=o_name,
                                distance_m=dist,
                                category="robot_obstacle",
                            )
                        )
            if carried_geom is not None:
                c_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, carried_geom)
                if c_id != -1:
                    for o_name, o_id in obs_ids:
                        pair_key = frozenset((carried_geom, o_name))
                        if pair_key in seen_dynamic_pairs:
                            continue
                        dist = float(mujoco.mj_geomDistance(self.model, data, c_id, o_id, dist_cutoff, None))
                        if dist <= effective_thresh:
                            seen_dynamic_pairs.add(pair_key)
                            robot_table.append(
                                ContactPair(
                                    geom1=carried_geom,
                                    geom2=o_name,
                                    distance_m=dist,
                                    category="carried_collision",
                                )
                            )
                    for t_name, t_id in self._table_all_ids:
                        pair_key = frozenset((carried_geom, t_name))
                        if pair_key in seen_dynamic_pairs:
                            continue
                        dist = float(mujoco.mj_geomDistance(self.model, data, c_id, t_id, dist_cutoff, None))
                        thresh = self.contact_distance_threshold_m if t_name == "table_top" else effective_thresh
                        if dist <= thresh:
                            seen_dynamic_pairs.add(pair_key)
                            robot_table.append(
                                ContactPair(
                                    geom1=carried_geom,
                                    geom2=t_name,
                                    distance_m=dist,
                                    category="carried_collision",
                                )
                            )

        has_table = len(robot_table) > 0
        has_self = len(self_cols) > 0
        is_free = not has_table and not has_self

        if is_free:
            summary = "Collision-free (no robot-table or self-collisions)"
        else:
            details = [
                f"{p.geom1}<->{p.geom2} (dist={p.distance_m:.4f} m)"
                for p in (*robot_table, *self_cols)
            ]
            summary = "Collision detected: " + "; ".join(details)

        return CollisionReport(
            is_collision_free=is_free,
            has_robot_table_collision=has_table,
            has_self_collision=has_self,
            robot_table_collisions=tuple(robot_table),
            self_collisions=tuple(self_cols),
            other_contacts=tuple(others),
            summary=summary,
        )

    def _attach_carried_geom(
        self,
        reference_data: mujoco.MjData,
        carried_geom: str,
    ) -> None:
        """Transform ``carried_geom``'s parent freejoint from ``reference_data`` onto candidate ``tool_tip``."""
        geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, carried_geom)
        if geom_id == -1:
            return
        body_id = int(self.model.geom_bodyid[geom_id])
        jnt_start = int(self.model.body_jntadr[body_id])
        jnt_cnt = int(self.model.body_jntnum[body_id])
        free_jid = next(
            (
                jid
                for jid in range(jnt_start, jnt_start + jnt_cnt)
                if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
            ),
            -1,
        )
        if free_jid == -1:
            return
        qadr = int(self.model.jnt_qposadr[free_jid])

        site_id = self.kinematics.site_id
        r_tool_ref = reference_data.site_xmat[site_id].reshape(3, 3)
        p_tool_ref = reference_data.site_xpos[site_id]
        q_tool_ref = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(q_tool_ref, r_tool_ref.reshape(9))
        q_tool_ref_inv = np.array([q_tool_ref[0], -q_tool_ref[1], -q_tool_ref[2], -q_tool_ref[3]], dtype=float)

        p_body_ref = reference_data.xpos[body_id]
        q_body_ref = reference_data.xquat[body_id]
        p_local = r_tool_ref.T @ (p_body_ref - p_tool_ref)
        q_local = np.zeros(4, dtype=float)
        mujoco.mju_mulQuat(q_local, q_tool_ref_inv, q_body_ref)

        mujoco.mj_kinematics(self.model, self._scratch_data)
        r_tool_new = self._scratch_data.site_xmat[site_id].reshape(3, 3)
        p_tool_new = self._scratch_data.site_xpos[site_id]
        q_tool_new = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(q_tool_new, r_tool_new.reshape(9))

        p_body_new = p_tool_new + r_tool_new @ p_local
        q_body_new = np.zeros(4, dtype=float)
        mujoco.mju_mulQuat(q_body_new, q_tool_new, q_local)
        self._scratch_data.qpos[qadr : qadr + 3] = p_body_new
        self._scratch_data.qpos[qadr + 3 : qadr + 7] = q_body_new

    def check_configuration(
        self,
        joint_angles_rad: Sequence[float] | np.ndarray,
        finger_width_m: float | None = None,
        min_clearance_m: float = 0.0,
        reference_data: mujoco.MjData | None = None,
        obstacle_geoms: frozenset[str] | Sequence[str] = (),
        carried_geom: str | None = None,
    ) -> CollisionReport:
        """Evaluate collisions for a candidate joint configuration without mutating live state."""
        angles = np.asarray(joint_angles_rad, dtype=float)
        if angles.shape != (self.kinematics.num_joints,):
            raise ValueError(
                f"Expected {self.kinematics.num_joints} joint angles, got shape {angles.shape}"
            )
        mujoco.mj_resetData(self.model, self._scratch_data)
        if reference_data is not None:
            self._scratch_data.qpos[:] = reference_data.qpos[:]
        self._scratch_data.qpos[self.kinematics.qpos_adrs] = angles
        if finger_width_m is not None and len(self._finger_qpos_adrs) == 2:
            half_width = max(0.0, 0.5 * float(finger_width_m))
            for adr in self._finger_qpos_adrs:
                self._scratch_data.qpos[adr] = half_width
        if reference_data is not None and carried_geom is not None:
            self._attach_carried_geom(reference_data, carried_geom)
        mujoco.mj_forward(self.model, self._scratch_data)
        return self.check_state(
            self._scratch_data,
            run_forward=False,
            min_clearance_m=min_clearance_m,
            obstacle_geoms=obstacle_geoms,
            carried_geom=carried_geom,
        )
