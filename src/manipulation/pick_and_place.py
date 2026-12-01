"""Reusable physical pick-and-place executor using IK, controller, gripper, and verifiers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Sequence

import mujoco
import numpy as np

from manipulation.collision_checker import CollisionChecker
from manipulation.config import PickPlaceConfig
from manipulation.controller import RobotController
from manipulation.fault_injection import FaultConfig, FaultInjector, FaultType
from manipulation.gripper import GripperController
from manipulation.kinematics import ForwardKinematics, InverseKinematicsSolver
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
    ) -> None:
        self.model = model
        self.data = data
        self.fk = fk
        self.ik_solver = ik_solver
        self.arm_controller = arm_controller
        self.gripper = gripper
        self.collision_checker = collision_checker
        self.objects = objects
        self.config = config
        self.grasp_verifier = GraspVerifier(fk, gripper, objects, config)
        self.placement_verifier = PlacementVerifier(objects, config)

    def _move_ee_to(
        self,
        target_xyz: Sequence[float],
        duration_s: float,
        viewer: Any,
        realtime: bool,
        check_collisions: bool = True,
    ) -> tuple[bool, str]:
        """Solve IK, validate limits/table collisions, and execute arm motion."""
        seed = self.arm_controller.get_actual_joint_positions_rad()
        ik_res = self.ik_solver.solve(target_xyz, initial_angles_rad=seed)
        if not ik_res.converged:
            return False, f"IK failed for {list(np.round(target_xyz, 4))}: {ik_res.reason}"

        ok, lim_msg = self.arm_controller.validate_joint_limits_rad(
            ik_res.joint_angles_rad
        )
        if not ok:
            return False, f"Joint limit validation failed: {lim_msg}"

        if check_collisions:
            col = self.collision_checker.check_configuration(ik_res.joint_angles_rad)
            if not col.is_collision_free:
                return False, f"Unsafe target rejected: {col.summary}"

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

            # 1. Open gripper before approach.
            open_status = self.gripper.open(viewer=viewer, realtime=realtime)
            if open_status.aborted:
                return self._fail(
                    target_name, active_fault.fault_type, "OPEN_GRIPPER",
                    open_status.reason, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
                )

            # Compute nominal grasp pose from vision estimate (when provided)
            # or from the simulator object pose (manual / Milestone 5 mode).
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

            # 2. Move above object.
            ok, msg = self._move_ee_to(
                approach_xyz, self.config.move_duration_s, viewer, realtime
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "APPROACH",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
                )

            # 3. Descend to grasp height.
            ok, msg = self._move_ee_to(
                grasp_xyz, self.config.move_duration_s, viewer, realtime
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "DESCEND_TO_GRASP",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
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
                lift_xyz, self.config.move_duration_s, viewer, realtime
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "LIFT",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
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
                    mid_xyz, 0.7 * self.config.move_duration_s, viewer, realtime
                )
                if not ok:
                    return self._fail(
                        target_name, active_fault.fault_type, "TRANSPORT",
                        msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
                    )
                self.gripper.open(viewer=viewer, realtime=realtime)
                self._step_physics(self.config.release_settle_steps, viewer, realtime)

            ok, msg = self._move_ee_to(
                transport_xyz, self.config.move_duration_s, viewer, realtime
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "TRANSPORT",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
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

            # 8. Lower object to destination surface.
            place_z = (
                self.config.table_surface_z_m
                + spec.half_height_m
                + spec.grasp_z_offset_m
                + self.config.place_clearance_m
            )
            place_xyz = np.array([actual_place_xy[0], actual_place_xy[1], place_z], dtype=float)
            ok, msg = self._move_ee_to(
                place_xyz, self.config.move_duration_s, viewer, realtime
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "PLACE_DESCEND",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
                )

            # 9. Open gripper to release and allow object to settle.
            release_status = self.gripper.open(viewer=viewer, realtime=realtime)
            if release_status.aborted:
                return self._fail(
                    target_name, active_fault.fault_type, "RELEASE",
                    release_status.reason, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
                )
            self._step_physics(self.config.release_settle_steps, viewer, realtime)

            # 10. Retreat cleanly upward above destination.
            ok, msg = self._move_ee_to(
                transport_xyz, self.config.move_duration_s, viewer, realtime
            )
            trajectory.append(self.objects.get_pose(target_name).position_m.copy())
            if not ok:
                return self._fail(
                    target_name, active_fault.fault_type, "RETREAT",
                    msg, initial_xyz, dest, grasp_ver, transport_ver, place_ver, trajectory,
                )

            # 11. Independent placement verification against intended destination.
            place_ver = self.placement_verifier.verify(target_name, dest)
            logger.info(
                "Placement verification: %s (%s)",
                place_ver.outcome.value,
                place_ver.reason,
            )
            final_xyz = self.objects.get_pose(target_name).position_m.copy()
            success = place_ver.outcome == PlacementOutcome.PLACEMENT_SUCCESS
            return PickPlaceResult(
                success=success,
                object_name=target_name,
                fault_type=active_fault.fault_type,
                failure_stage=None if success else "PLACEMENT_VERIFICATION",
                reason=place_ver.reason,
                initial_object_xyz=initial_xyz,
                final_object_xyz=final_xyz,
                destination_xy=dest,
                grasp_verification=grasp_ver,
                transport_verification=transport_ver,
                placement_verification=place_ver,
                object_trajectory_xyz=tuple(trajectory),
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
    ) -> PickPlaceResult:
        final_xyz = self.objects.get_pose(object_name).position_m.copy()
        logger.warning("Pick-and-place failed at %s: %s", stage, reason)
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
        )
