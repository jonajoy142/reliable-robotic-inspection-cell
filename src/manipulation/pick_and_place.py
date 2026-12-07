"""Reusable physical pick-and-place executor using IK, controller, gripper, and verifiers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Sequence

import mujoco
import numpy as np

from manipulation.collision_checker import CollisionChecker
from manipulation.config import PickPlaceConfig
from manipulation.controller import RobotController
from manipulation.fault_injection import FaultConfig, FaultInjector, FaultType
from manipulation.gripper import GripperController
from manipulation.kinematics import (
    ForwardKinematics,
    IKResult,
    InverseKinematicsSolver,
    PoseIKResult,
    PoseInverseKinematicsSolver,
    desired_tilted_gripper_rotation,
)
from manipulation.objects import ObjectManager
from manipulation.verification import (
    GraspVerificationResult,
    GraspVerifier,
    PlacementOutcome,
    PlacementVerificationResult,
    PlacementVerifier,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PickPlaceResult:
    """Complete execution trace and independent verification outcome."""

    success: bool
    object_name: str
    fault_type: FaultType
    failure_stage: str | None
    reason: str
    initial_object_xyz: np.ndarray
    final_object_xyz: np.ndarray
    destination_xy: tuple[float, float]
    grasp_verification: GraspVerificationResult | None
    transport_verification: GraspVerificationResult | None
    placement_verification: PlacementVerificationResult | None
    object_trajectory_xyz: tuple[np.ndarray, ...]
    pose_relaxation_used: bool = False
    max_tilt_deg: float = 0.0
    pose_relaxation_events: tuple[dict[str, Any], ...] = ()


class PickAndPlaceExecutor:
    """Orchestrates validated approach, grasp, lift, transport, release, and verification."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        fk: ForwardKinematics,
        ik_solver: InverseKinematicsSolver,
        arm_controller: RobotController,
        gripper: GripperController,
        collision_checker: CollisionChecker,
        objects: ObjectManager,
        config: PickPlaceConfig,
        pose_ik_solver: PoseInverseKinematicsSolver | None = None,
        orientation_relaxation_tilts_deg: Sequence[float] = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0),
        check_dynamic_obstacles: bool = False,
    ) -> None:
        self.model = model
        self.data = data
        self.fk = fk
        self.ik_solver = ik_solver
        self.pose_ik_solver = pose_ik_solver
        self.orientation_relaxation_tilts_deg = tuple(float(t) for t in orientation_relaxation_tilts_deg)
        self.check_dynamic_obstacles = bool(check_dynamic_obstacles)
        self.arm_controller = arm_controller
        self.gripper = gripper
        self.collision_checker = collision_checker
        self.objects = objects
        self.config = config
        self.grasp_verifier = GraspVerifier(fk, gripper, objects, config)
        self.placement_verifier = PlacementVerifier(objects, config)

    def _solve_valid_ee_target(
        self,
        target_xyz: Sequence[float],
        check_collisions: bool = True,
        finger_width_m: float | None = None,
        min_clearance_m: float = 0.0,
        obstacle_geoms: frozenset[str] = frozenset(),
        carried_geom: str | None = None,
        forced_yaw_rad: float | None = None,
        max_tilt_deg: float | None = None,
    ) -> tuple[bool, IKResult | PoseIKResult | None, str, float]:
        """Solve IK (6D vertical preferred, vertical yaw/pitch relaxations) and validate limits/collisions."""
        seed = self.arm_controller.get_actual_joint_positions_rad()
        ref_data = self.data if (obstacle_geoms or carried_geom is not None) else None

        if self.pose_ik_solver is None:
            ik_res = self.ik_solver.solve(target_xyz, initial_angles_rad=seed)
            if not ik_res.converged:
                return False, None, f"IK failed for {list(np.round(target_xyz, 4))}: {ik_res.reason}", 0.0
            ok, lim_msg = self.arm_controller.validate_joint_limits_rad(ik_res.joint_angles_rad)
            if not ok:
                return False, None, f"Joint limit validation failed: {lim_msg}", 0.0
            if check_collisions:
                col = self.collision_checker.check_configuration(
                    ik_res.joint_angles_rad,
                    finger_width_m=finger_width_m,
                    min_clearance_m=min_clearance_m,
                    reference_data=ref_data,
                    obstacle_geoms=obstacle_geoms,
                    carried_geom=carried_geom,
                )
                if not col.is_collision_free:
                    return False, None, f"Unsafe target rejected: {col.summary}", 0.0
            return True, ik_res, "Valid target", 0.0

        base_anchor = self.fk.get_joint_world_anchor(0)[:2]
        radial_yaw = math.atan2(float(target_xyz[1]) - float(base_anchor[1]), float(target_xyz[0]) - float(base_anchor[0]))
        last_failure = "No relaxation candidate evaluated"

        def _try_pose(yaw_val: float, tilt_deg: float) -> tuple[bool, PoseIKResult | None, str]:
            target_rot = desired_tilted_gripper_rotation(yaw_val, math.radians(tilt_deg))
            pose_res = self.pose_ik_solver.solve(target_xyz, target_rot, initial_angles_rad=seed)  # type: ignore[union-attr]
            if not pose_res.converged:
                return False, None, pose_res.reason
            ok_lim, lim_msg = self.arm_controller.validate_joint_limits_rad(pose_res.joint_angles_rad)
            if not ok_lim:
                return False, None, f"Joint limits: {lim_msg}"
            if check_collisions:
                col = self.collision_checker.check_configuration(
                    pose_res.joint_angles_rad,
                    finger_width_m=finger_width_m,
                    min_clearance_m=min_clearance_m,
                    reference_data=ref_data,
                    obstacle_geoms=obstacle_geoms,
                    carried_geom=carried_geom,
                )
                if not col.is_collision_free:
                    return False, None, f"Collision at yaw={math.degrees(yaw_val):.0f}deg tilt={tilt_deg:.0f}deg: {col.summary}"
            return True, pose_res, "OK"

        # 1. Preferred vertical orientation (0 deg tilt) across default yaw then orthogonal jaw yaws.
        if forced_yaw_rad is not None:
            yaw_candidates: tuple[float, ...] = (float(forced_yaw_rad),)
        elif check_collisions and (obstacle_geoms or carried_geom is not None):
            yaw_candidates = (radial_yaw, math.pi / 2.0, 0.0)
        else:
            yaw_candidates = (radial_yaw,)

        tilts = tuple(
            t
            for t in self.orientation_relaxation_tilts_deg
            if max_tilt_deg is None or t <= float(max_tilt_deg) + 1e-9
        )
        if 0.0 in tilts:
            for yaw_val in yaw_candidates:
                ok_p, pose_res, err_msg = _try_pose(yaw_val, 0.0)
                if ok_p and pose_res is not None:
                    return True, pose_res, f"Valid 6D target (tilt=0deg, yaw={math.degrees(yaw_val):.0f}deg)", 0.0
                last_failure = err_msg

        # 2. If strictly vertical is unreachable or collides, evaluate collision-free pitch relaxations.
        pitch_yaw = float(forced_yaw_rad) if forced_yaw_rad is not None else radial_yaw
        for tilt_deg in tilts:
            if tilt_deg == 0.0:
                continue
            ok_p, pose_res, err_msg = _try_pose(pitch_yaw, tilt_deg)
            if ok_p and pose_res is not None:
                return True, pose_res, f"Valid 6D target (tilt={tilt_deg:.0f}deg)", tilt_deg
            last_failure = err_msg

        max_tested = max(tilts) if tilts else 0.0
        return (
            False,
            None,
            f"6D pose IK unreachable at {list(np.round(target_xyz, 4))} across tilts 0..{max_tested:.0f}deg ({last_failure})",
            0.0,
        )

    def _validate_ee_target(
        self,
        target_xyz: Sequence[float],
        check_collisions: bool = True,
        finger_width_m: float | None = None,
        min_clearance_m: float = 0.0,
        obstacle_geoms: frozenset[str] = frozenset(),
        carried_geom: str | None = None,
        forced_yaw_rad: float | None = None,
        max_tilt_deg: float | None = None,
    ) -> tuple[bool, IKResult | PoseIKResult | None, str]:
        """Solve IK and validate joint limits and static/dynamic collision clearance."""
        ok, res, msg, _ = self._solve_valid_ee_target(
            target_xyz,
            check_collisions=check_collisions,
            finger_width_m=finger_width_m,
            min_clearance_m=min_clearance_m,
            obstacle_geoms=obstacle_geoms,
            carried_geom=carried_geom,
            forced_yaw_rad=forced_yaw_rad,
            max_tilt_deg=max_tilt_deg,
        )
        return ok, res, msg

    def _is_descent_path_collision_free(
        self,
        start_xyz: Sequence[float],
        end_xyz: Sequence[float],
        finger_width_m: float,
        min_clearance_m: float = 0.0,
        obstacle_geoms: frozenset[str] = frozenset(),
    ) -> bool:
        """Sample approach-to-target waypoints to detect finger-pad or link grazing early."""
        start = np.asarray(start_xyz, dtype=float)
        end = np.asarray(end_xyz, dtype=float)
        for alpha in (0.35, 0.65, 0.85, 1.0):
            waypoint = start + alpha * (end - start)
            ok, _, _ = self._validate_ee_target(
                waypoint,
                check_collisions=True,
                finger_width_m=finger_width_m,
                min_clearance_m=min_clearance_m,
                obstacle_geoms=obstacle_geoms,
                carried_geom=None,
            )
            if not ok:
                return False
        return True

    def _resolve_collision_free_approach_width(
        self,
        approach_xyz: Sequence[float],
        grasp_xyz: Sequence[float],
        object_width_m: float,
        obstacle_geoms: frozenset[str] = frozenset(),
    ) -> float:
        """Select a pre-grasp jaw width with >= 4.5 mm obstacle clearance when needed."""
        default_w = float(self.gripper.config.open_width_m)
        min_safe_w = min(default_w, float(object_width_m) + 0.012)
        candidates = [default_w]
        for margin in (0.028, 0.022, 0.016, 0.012):
            cand = min(default_w, round(float(object_width_m) + margin, 4))
            if cand >= min_safe_w - 1e-6 and all(abs(cand - prev) > 1e-4 for prev in candidates):
                candidates.append(cand)

        for min_clear in (0.0045, 0.0):
            for width in candidates:
                ok_app, _, _ = self._validate_ee_target(
                    approach_xyz,
                    check_collisions=True,
                    finger_width_m=width,
                    min_clearance_m=min_clear,
                    obstacle_geoms=obstacle_geoms,
                )
                if not ok_app:
                    continue
                if self._is_descent_path_collision_free(
                    approach_xyz,
                    grasp_xyz,
                    finger_width_m=width,
                    min_clearance_m=min_clear,
                    obstacle_geoms=obstacle_geoms,
                ):
                    if abs(width - default_w) > 1e-4:
                        logger.info(
                            "Adaptive approach width reduced %.3f m -> %.3f m (clearance>=%.4f m)",
                            default_w,
                            width,
                            min_clear,
                        )
                    return width
        return default_w

    def _is_joint_descent_collision_free(
        self,
        start_xyz: Sequence[float],
        end_xyz: Sequence[float],
        finger_width_m: float,
        min_clearance_m: float = 0.0,
        obstacle_geoms: frozenset[str] = frozenset(),
        carried_geom: str | None = None,
        forced_yaw_rad: float | None = None,
        max_tilt_deg: float | None = None,
        release_width_m: float | None = None,
    ) -> bool:
        """Check joint-space cosine trajectory midpoints matching RobotController.move_to_rad."""
        ok_s, ik_s, _ = self._validate_ee_target(
            start_xyz,
            check_collisions=True,
            finger_width_m=finger_width_m,
            min_clearance_m=min_clearance_m,
            obstacle_geoms=obstacle_geoms,
            carried_geom=carried_geom,
            forced_yaw_rad=forced_yaw_rad,
            max_tilt_deg=max_tilt_deg,
        )
        if not ok_s or ik_s is None:
            return False
        ok_e, ik_e, _ = self._validate_ee_target(
            end_xyz,
            check_collisions=True,
            finger_width_m=finger_width_m,
            min_clearance_m=min_clearance_m,
            obstacle_geoms=obstacle_geoms,
            carried_geom=carried_geom,
            forced_yaw_rad=forced_yaw_rad,
            max_tilt_deg=max_tilt_deg,
        )
        if not ok_e or ik_e is None:
            return False
        ref_data = self.data if (obstacle_geoms or carried_geom is not None) else None
        q0 = ik_s.joint_angles_rad
        q1 = ik_e.joint_angles_rad
        for u in (0.25, 0.50, 0.75, 0.90):
            q_mid = q0 + u * (q1 - q0)
            col = self.collision_checker.check_configuration(
                q_mid,
                finger_width_m=finger_width_m,
                min_clearance_m=min_clearance_m,
                reference_data=ref_data,
                obstacle_geoms=obstacle_geoms,
                carried_geom=carried_geom,
            )
            if not col.is_collision_free:
                return False
        if release_width_m is not None:
            col_rel = self.collision_checker.check_configuration(
                q1,
                finger_width_m=release_width_m,
                min_clearance_m=min_clearance_m,
                reference_data=ref_data,
                obstacle_geoms=obstacle_geoms,
                carried_geom=None,
            )
            if not col_rel.is_collision_free:
                return False
        return True

    def _resolve_collision_free_placement(
        self,
        primary_xy: tuple[float, float],
        base_place_z: float,
        transport_z: float,
        holding_width_m: float,
        alternate_destinations_xy: Sequence[tuple[float, float]],
        obstacle_geoms: frozenset[str] = frozenset(),
        carried_geom: str | None = None,
        release_width_m: float | None = None,
    ) -> tuple[tuple[float, float], float, float | None] | None:
        """Find a collision-free slot, wrist yaw, micro-shift, or release height along descent."""
        max_safe_z = float(transport_z) - 0.035
        slots: list[tuple[float, float]] = [primary_xy]
        for slot in alternate_destinations_xy:
            if slot != primary_xy and slot not in slots:
                slots.append((float(slot[0]), float(slot[1])))

        candidate_slots = list(slots)
        if obstacle_geoms:
            bin_cx = float(primary_xy[0])
            for slot_xy in slots:
                for dx, dy in (
                    (0.0, -0.010),
                    (0.0, 0.010),
                    (-0.015, 0.0),
                    (0.015, 0.0),
                    (-0.015, -0.010),
                    (0.015, -0.010),
                    (-0.015, 0.010),
                    (0.015, 0.010),
                    (0.0, -0.025),
                    (0.0, 0.025),
                    (-0.025, 0.0),
                    (0.025, 0.0),
                ):
                    cx = round(slot_xy[0] + dx, 4)
                    cy = round(slot_xy[1] + dy, 4)
                    # Keep safe margin from bin front/back walls (0.180..0.430) and side walls.
                    if (
                        abs(cx - bin_cx) <= 0.025
                        and 0.235 <= cy <= 0.375
                        and (cx, cy) not in candidate_slots
                    ):
                        candidate_slots.append((cx, cy))

        yaw_choices: tuple[float | None, ...] = (
            (None, math.pi / 2.0, 0.0) if self.pose_ik_solver is not None else (None,)
        )
        tilt_caps: tuple[float | None, ...] = (
            (0.0, 20.0) if self.pose_ik_solver is not None else (None,)
        )

        for tilt_cap in tilt_caps:
            for min_clear in (0.006, 0.002, 0.0005):
                # 1. Prefer nominal release height (dz = 0.0): try default yaw first, then orthogonal yaws.
                for yaw_val in yaw_choices:
                    for slot_xy in candidate_slots:
                        top_pt = np.array([slot_xy[0], slot_xy[1], transport_z], dtype=float)
                        cand_pt = np.array([slot_xy[0], slot_xy[1], base_place_z], dtype=float)
                        if self._is_joint_descent_collision_free(
                            top_pt,
                            cand_pt,
                            finger_width_m=holding_width_m,
                            min_clearance_m=min_clear,
                            obstacle_geoms=obstacle_geoms,
                            carried_geom=carried_geom,
                            forced_yaw_rad=yaw_val,
                            max_tilt_deg=tilt_cap,
                            release_width_m=release_width_m,
                        ):
                            if slot_xy != primary_xy or yaw_val is not None:
                                logger.info(
                                    "Adaptive placement selected (%.3f, %.3f) yaw=%s tilt_cap=%s (clear>=%.4f m)",
                                    slot_xy[0],
                                    slot_xy[1],
                                    f"{math.degrees(yaw_val):.0f}deg" if yaw_val is not None else "radial",
                                    f"{tilt_cap:.0f}deg" if tilt_cap is not None else "none",
                                    min_clear,
                                )
                            return slot_xy, base_place_z, yaw_val

                # 2. If all slots graze at nominal height, allow bounded higher release clearance.
                for yaw_val in yaw_choices:
                    for slot_xy in candidate_slots:
                        top_pt = np.array([slot_xy[0], slot_xy[1], transport_z], dtype=float)
                        for dz in (0.004, 0.008, 0.012):
                            cand_z = base_place_z + dz
                            if cand_z > max_safe_z:
                                break
                            cand_pt = np.array([slot_xy[0], slot_xy[1], cand_z], dtype=float)
                            if self._is_joint_descent_collision_free(
                                top_pt,
                                cand_pt,
                                finger_width_m=holding_width_m,
                                min_clearance_m=min_clear,
                                obstacle_geoms=obstacle_geoms,
                                carried_geom=carried_geom,
                                forced_yaw_rad=yaw_val,
                                max_tilt_deg=tilt_cap,
                                release_width_m=release_width_m,
                            ):
                                logger.info(
                                    "Adaptive placement selected slot=(%.3f, %.3f) z=%.4f m (dz=+%.3f m, clear>=%.4f m)",
                                    slot_xy[0],
                                    slot_xy[1],
                                    cand_z,
                                    dz,
                                    min_clear,
                                )
                                return slot_xy, cand_z, yaw_val
        return None

    def _move_ee_to(
        self,
        target_xyz: Sequence[float],
        duration_s: float,
        viewer: Any,
        realtime: bool,
        check_collisions: bool = True,
        stage_label: str = "MOVE",
        relaxation_log: list[dict[str, Any]] | None = None,
        obstacle_geoms: frozenset[str] = frozenset(),
        carried_geom: str | None = None,
        forced_yaw_rad: float | None = None,
        max_tilt_deg: float | None = None,
    ) -> tuple[bool, str]:
        """Solve IK, validate limits/table/dynamic collisions, and execute arm motion."""
        ok, ik_res, msg, tilt_deg = self._solve_valid_ee_target(
            target_xyz,
            check_collisions=check_collisions,
            obstacle_geoms=obstacle_geoms,
            carried_geom=carried_geom,
            forced_yaw_rad=forced_yaw_rad,
            max_tilt_deg=max_tilt_deg,
        )
        if not ok or ik_res is None:
            if relaxation_log is not None and self.pose_ik_solver is not None:
                relaxation_log.append(
                    {
                        "stage": stage_label,
                        "target_xyz_m": [round(float(v), 4) for v in target_xyz],
                        "tilt_deg": None,
                        "relaxed": False,
                        "reachable": False,
                        "reason": msg,
                    }
                )
            return False, msg

        if relaxation_log is not None and self.pose_ik_solver is not None:
            relaxation_log.append(
                {
                    "stage": stage_label,
                    "target_xyz_m": [round(float(v), 4) for v in target_xyz],
                    "tilt_deg": float(tilt_deg),
                    "relaxed": tilt_deg > 0.0,
                    "reachable": True,
                }
            )

        move_res = self.arm_controller.move_to_rad(
            ik_res.joint_angles_rad,
            duration_s=duration_s,
            viewer=viewer,
            realtime=realtime,
            collision_checker=self.collision_checker if check_collisions else None,
            abort_on_collision=check_collisions,
        )
        if not move_res.success:
            return False, f"Arm motion failed: {move_res.reason}"
        return True, "Reached target"

    def _step_physics(
        self,
        steps: int,
        viewer: Any,
        realtime: bool,
    ) -> None:
        dt = float(self.model.opt.timestep)
        for _ in range(steps):
            if viewer is not None and not viewer.is_running():
                break
            mujoco.mj_step(self.model, self.data)
            if viewer is not None:
                viewer.sync()
            if realtime:
                import time

                time.sleep(dt)

    def execute(
        self,
        object_name: str | None = None,
        destination_xy: Sequence[float] | None = None,
        fault: FaultConfig | None = None,
        viewer: Any = None,
        realtime: bool = False,
        estimated_object_xyz: Sequence[float] | None = None,
        adaptive_approach_width: bool = False,
        adaptive_placement: bool = False,
        alternate_destinations_xy: Sequence[tuple[float, float]] = (),
    ) -> PickPlaceResult:
        """Run a full physical pick-and-place sequence with independent verification."""
        target_name = object_name or self.config.default_target_object
        dest = (
            (self.config.default_destination_x_m, self.config.default_destination_y_m)
            if destination_xy is None
            else (float(destination_xy[0]), float(destination_xy[1]))
        )
        active_fault = fault or FaultConfig()
        spec = self.objects.get_spec(target_name)
        injector = FaultInjector(self.model)

        trajectory: list[np.ndarray] = []
        relaxation_log: list[dict[str, Any]] = []
        obstacle_geoms = (
            frozenset(
                sp.geom_name
                for nm, sp in self.objects.specs.items()
                if nm != target_name
            )
            if self.check_dynamic_obstacles
            else frozenset()
        )
        carried_geom = spec.geom_name if self.check_dynamic_obstacles else None
        initial_pose = self.objects.get_pose(target_name)
        initial_xyz = initial_pose.position_m.copy()
        trajectory.append(initial_xyz.copy())

        grasp_ver: GraspVerificationResult | None = None
        transport_ver: GraspVerificationResult | None = None
        place_ver: PlacementVerificationResult | None = None

        try:
            injector.apply_model_faults(
                active_fault,
                geom_names=(
                    self.gripper.config.finger_pad_geoms[0],
                    self.gripper.config.finger_pad_geoms[1],
                    spec.geom_name,
                ),
            )

            # 1. Pre-compute nominal grasp target so adaptive approach width can avoid grazing walls.
            if estimated_object_xyz is not None:
                obj_xyz = np.asarray(estimated_object_xyz, dtype=float)
                if obj_xyz.shape != (3,) or not np.all(np.isfinite(obj_xyz)):
                    return self._fail(
                        target_name,
                        active_fault.fault_type,
                        "LOCALISE_TARGET",
                        f"Invalid estimated_object_xyz: {estimated_object_xyz!r}",
                        initial_xyz,
                        dest,
                        grasp_ver,
                        transport_ver,
                        place_ver,
                        trajectory,
                    )
            else:
                obj_xyz = self.objects.get_pose(target_name).position_m
            grasp_xyz = np.array(
                [obj_xyz[0], obj_xyz[1], obj_xyz[2] + spec.grasp_z_offset_m],
                dtype=float,
            )
            if active_fault.fault_type == FaultType.MISSED_GRASP:
                grasp_xyz[0] += active_fault.grasp_xy_offset_m[0]
                grasp_xyz[1] += active_fault.grasp_xy_offset_m[1]

            approach_z = max(
                grasp_xyz[2] + self.config.approach_height_m,
                self.config.table_surface_z_m + self.config.approach_height_m,
            )
            approach_xyz = np.array([grasp_xyz[0], grasp_xyz[1], approach_z], dtype=float)

            # Open gripper before approach (narrowing only when enabled and needed for clearance).
            open_target_width = (
                self._resolve_collision_free_approach_width(
                    approach_xyz, grasp_xyz, spec.width_m, obstacle_geoms=obstacle_geoms
                )
                if adaptive_approach_width
                else self.gripper.config.open_width_m
            )
            open_status = self.gripper.open(
                width_m=open_target_width, viewer=viewer, realtime=realtime
            )
            if open_status.aborted:
                return self._fail(
                    target_name, active_fault.fault_type, "OPEN_GRIPPER",
                    open_status.reason, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
                )

            # 2. Move above object.
            ok, msg = self._move_ee_to(
                approach_xyz, self.config.move_duration_s, viewer, realtime,
                stage_label="APPROACH", relaxation_log=relaxation_log,
                obstacle_geoms=obstacle_geoms,
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "APPROACH",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                )

            # 3. Descend to grasp height (skip sibling-object clearance if MISSED_GRASP intentionally shifts target).
            desc_obstacles = (
                frozenset()
                if active_fault.fault_type == FaultType.MISSED_GRASP
                else obstacle_geoms
            )
            ok, msg = self._move_ee_to(
                grasp_xyz, self.config.move_duration_s, viewer, realtime,
                stage_label="DESCEND_TO_GRASP", relaxation_log=relaxation_log,
                obstacle_geoms=desc_obstacles,
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "DESCEND_TO_GRASP",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                )

            # 4. Close gripper around object and settle physics.
            close_target = (
                active_fault.insufficient_close_width_m
                if active_fault.fault_type == FaultType.INSUFFICIENT_CLOSURE
                else self.gripper.config.close_width_m
            )
            close_status = self.gripper.close(
                target_width_m=close_target, viewer=viewer, realtime=realtime
            )
            if close_status.aborted:
                return self._fail(
                    target_name, active_fault.fault_type, "CLOSE_GRIPPER",
                    close_status.reason, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
                )
            self._step_physics(self.config.grasp_settle_steps, viewer, realtime)
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())

            # 5. Lift object clear of table.
            lift_xyz = np.array(
                [
                    grasp_xyz[0],
                    grasp_xyz[1],
                    self.config.table_surface_z_m + self.config.lift_height_m,
                ],
                dtype=float,
            )
            ok, msg = self._move_ee_to(
                lift_xyz, self.config.move_duration_s, viewer, realtime,
                stage_label="LIFT", relaxation_log=relaxation_log,
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "LIFT",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                )

            # 6. Independent grasp verification after lifting.
            grasp_ver = self.grasp_verifier.verify(
                target_name,
                initial_object_z_m=float(initial_xyz[2]),
                expect_lifted=True,
                previously_grasped=False,
            )
            logger.info("Post-lift grasp verification: %s (%s)", grasp_ver.state.value, grasp_ver.reason)
            if not grasp_ver.is_grasped:
                return self._fail(
                    target_name,
                    active_fault.fault_type,
                    "GRASP_VERIFICATION",
                    f"Grasp failed ({grasp_ver.state.value}): {grasp_ver.reason}",
                    initial_xyz,
                    dest,
                    grasp_ver,
                    transport_ver,
                    place_ver,
                    trajectory,
                )

            # 7. Transport above destination (inject mid-transport drop if configured).
            actual_place_xy = (
                (
                    dest[0] + active_fault.wrong_destination_offset_xy_m[0],
                    dest[1] + active_fault.wrong_destination_offset_xy_m[1],
                )
                if active_fault.fault_type == FaultType.WRONG_DESTINATION
                else dest
            )
            transport_xyz = np.array(
                [
                    actual_place_xy[0],
                    actual_place_xy[1],
                    self.config.table_surface_z_m + self.config.lift_height_m,
                ],
                dtype=float,
            )
            if active_fault.fault_type == FaultType.TRANSPORT_DROP:
                mid_xyz = 0.5 * (lift_xyz + transport_xyz)
                ok, msg = self._move_ee_to(
                    mid_xyz, 0.7 * self.config.move_duration_s, viewer, realtime,
                    stage_label="TRANSPORT_MID", relaxation_log=relaxation_log,
                )
                if not ok:
                    return self._fail(
                        target_name, active_fault.fault_type, "TRANSPORT",
                        msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                    )
                self.gripper.open(viewer=viewer, realtime=realtime)
                self._step_physics(self.config.release_settle_steps, viewer, realtime)

            ok, msg = self._move_ee_to(
                transport_xyz, self.config.move_duration_s, viewer, realtime,
                stage_label="TRANSPORT", relaxation_log=relaxation_log,
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "TRANSPORT",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                )

            transport_ver = self.grasp_verifier.verify(
                target_name,
                initial_object_z_m=float(initial_xyz[2]),
                expect_lifted=True,
                previously_grasped=True,
            )
            logger.info(
                "Post-transport grasp verification: %s (%s)",
                transport_ver.state.value,
                transport_ver.reason,
            )
            if not transport_ver.is_grasped:
                return self._fail(
                    target_name,
                    active_fault.fault_type,
                    "TRANSPORT_VERIFICATION",
                    f"Object dropped during transport ({transport_ver.state.value}): {transport_ver.reason}",
                    initial_xyz,
                    dest,
                    grasp_ver,
                    transport_ver,
                    place_ver,
                    trajectory,
                )

            # 8. Lower object to destination surface (adapting clearance/slot cleanly if enabled).
            base_place_z = (
                self.config.table_surface_z_m
                + spec.half_height_m
                + spec.grasp_z_offset_m
                + self.config.place_clearance_m
            )
            holding_w = float(self.gripper.get_opening_width_m())
            in_bin_release_width = (
                min(self.gripper.config.open_width_m, max(holding_w + 0.016, spec.width_m + 0.016))
                if (adaptive_placement and self.check_dynamic_obstacles)
                else float(self.gripper.config.open_width_m)
            )
            resolved_place_xy = actual_place_xy
            resolved_place_z = base_place_z
            resolved_place_yaw: float | None = None
            verify_dest = dest
            if adaptive_placement:
                alt_slots = (
                    ()
                    if active_fault.fault_type == FaultType.WRONG_DESTINATION
                    else alternate_destinations_xy
                )
                resolved = self._resolve_collision_free_placement(
                    actual_place_xy,
                    base_place_z=base_place_z,
                    transport_z=float(transport_xyz[2]),
                    holding_width_m=holding_w,
                    alternate_destinations_xy=alt_slots,
                    obstacle_geoms=obstacle_geoms,
                    carried_geom=carried_geom,
                    release_width_m=in_bin_release_width if self.check_dynamic_obstacles else None,
                )
                if resolved is not None:
                    resolved_place_xy, resolved_place_z, resolved_place_yaw = resolved
                    if resolved_place_xy != actual_place_xy or resolved_place_yaw is not None:
                        if resolved_place_xy != actual_place_xy and active_fault.fault_type != FaultType.WRONG_DESTINATION:
                            verify_dest = resolved_place_xy
                        alt_transport_xyz = np.array(
                            [resolved_place_xy[0], resolved_place_xy[1], transport_xyz[2]],
                            dtype=float,
                        )
                        ok, msg = self._move_ee_to(
                            alt_transport_xyz, 0.5 * self.config.move_duration_s if resolved_place_xy == actual_place_xy else self.config.move_duration_s,
                            viewer, realtime,
                            stage_label="TRANSPORT_ALT", relaxation_log=relaxation_log,
                            forced_yaw_rad=resolved_place_yaw,
                        )
                        trajectory.append(self.objects.get_pose(target_name).position_m.copy())
                        if not ok:
                            return self._fail(
                                target_name, active_fault.fault_type, "TRANSPORT",
                                msg, initial_xyz, verify_dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                            )
                        transport_xyz = alt_transport_xyz

            place_xyz = np.array(
                [resolved_place_xy[0], resolved_place_xy[1], resolved_place_z],
                dtype=float,
            )
            ok, msg = self._move_ee_to(
                place_xyz, self.config.move_duration_s, viewer, realtime,
                stage_label="PLACE_DESCEND", relaxation_log=relaxation_log,
                obstacle_geoms=obstacle_geoms,
                carried_geom=carried_geom,
                forced_yaw_rad=resolved_place_yaw,
                max_tilt_deg=20.0 if self.pose_ik_solver is not None else None,
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                # Retreat vertically clear of bin walls before reporting a placement abort.
                self._move_ee_to(
                    transport_xyz, 0.5 * self.config.move_duration_s, viewer, realtime, check_collisions=False,
                    forced_yaw_rad=resolved_place_yaw,
                )
                return self._fail(
                    target_name, active_fault.fault_type, "PLACE_DESCEND",
                    msg, initial_xyz, verify_dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                )

            # 9. Open gripper to release (bounded inside bin when obstacle checking active) and settle.
            release_status = self.gripper.open(
                width_m=in_bin_release_width, viewer=viewer, realtime=realtime
            )
            if release_status.aborted:
                return self._fail(
                    target_name, active_fault.fault_type, "RELEASE",
                    release_status.reason, initial_xyz, verify_dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                )
            self._step_physics(self.config.release_settle_steps, viewer, realtime)

            # 10. Retreat cleanly upward above destination.
            ok, msg = self._move_ee_to(
                transport_xyz, self.config.move_duration_s, viewer, realtime,
                stage_label="RETREAT", relaxation_log=relaxation_log,
                forced_yaw_rad=resolved_place_yaw,
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "RETREAT",
                    msg, initial_xyz, verify_dest, grasp_ver, transport_ver, place_ver, trajectory, relaxation_log,
                )

            # 11. Independent placement verification against intended destination.
            place_ver = self.placement_verifier.verify(target_name, verify_dest)
            logger.info(
                "Placement verification: %s (%s)",
                place_ver.outcome.value,
                place_ver.reason,
            )
            final_xyz = self.objects.get_pose(target_name).position_m.copy()
            success = place_ver.outcome == PlacementOutcome.PLACEMENT_SUCCESS
            tilts = [float(ev["tilt_deg"]) for ev in relaxation_log if ev.get("tilt_deg") is not None]
            return PickPlaceResult(
                success=success,
                object_name=target_name,
                fault_type=active_fault.fault_type,
                failure_stage=None if success else "PLACEMENT_VERIFICATION",
                reason=place_ver.reason,
                initial_object_xyz=initial_xyz,
                final_object_xyz=final_xyz,
                destination_xy=verify_dest,
                grasp_verification=grasp_ver,
                transport_verification=transport_ver,
                placement_verification=place_ver,
                object_trajectory_xyz=tuple(trajectory),
                pose_relaxation_used=any(bool(ev.get("relaxed")) for ev in relaxation_log),
                max_tilt_deg=max(tilts, default=0.0),
                pose_relaxation_events=tuple(relaxation_log),
            )
        finally:
            injector.restore()

    def _fail(
        self,
        object_name: str,
        fault_type: FaultType,
        stage: str,
        reason: str,
        initial_xyz: np.ndarray,
        dest: tuple[float, float],
        grasp_ver: GraspVerificationResult | None,
        transport_ver: GraspVerificationResult | None,
        place_ver: PlacementVerificationResult | None,
        trajectory: list[np.ndarray],
        relaxation_log: list[dict[str, Any]] | None = None,
    ) -> PickPlaceResult:
        final_xyz = self.objects.get_pose(object_name).position_m.copy()
        logger.warning("Pick-and-place failed at %s: %s", stage, reason)
        events = tuple(relaxation_log or ())
        tilts = [float(ev["tilt_deg"]) for ev in events if ev.get("tilt_deg") is not None]
        return PickPlaceResult(
            success=False,
            object_name=object_name,
            fault_type=fault_type,
            failure_stage=stage,
            reason=reason,
            initial_object_xyz=initial_xyz,
            final_object_xyz=final_xyz,
            destination_xy=dest,
            grasp_verification=grasp_ver,
            transport_verification=transport_ver,
            placement_verification=place_ver,
            object_trajectory_xyz=tuple(trajectory),
            pose_relaxation_used=any(bool(ev.get("relaxed")) for ev in events),
            max_tilt_deg=max(tilts, default=0.0),
            pose_relaxation_events=events,
        )
