"""Shared M13 precision fixture pick-and-place runner for 3-DOF and 6-DOF arms."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Sequence

import mujoco
import numpy as np

from manipulation import (
    CollisionChecker,
    CollisionConfig,
    ControllerConfig,
    FixturePlacementMetrics,
    FixturePlacementVerifier,
    ForwardKinematics,
    GripperConfig,
    GripperController,
    InverseKinematicsSolver,
    PoseInverseKinematicsSolver,
    RobotController,
    desired_vertical_gripper_rotation,
    get_project_root,
    load_model,
)
from manipulation.config import load_yaml_mapping
from perception import (
    BracketLocaliser,
    CameraConfig,
    InspectionFrameTree,
    RGBDCamera,
    TransformSE3,
    free_joint_addresses,
    pose_error_between,
    set_body_free_pose,
)


@dataclass(frozen=True)
class FixtureTrialResult:
    """Recorded metrics for a single M13 fixture pick-and-place trial."""

    arm_type: str
    condition: str
    seed: int
    initial_bracket_xyz_m: tuple[float, float, float]
    initial_bracket_yaw_deg: float
    target_fixture_xyz_m: tuple[float, float, float]
    target_fixture_yaw_deg: float
    perceived_bracket_xyz_m: tuple[float, float, float] | None
    perceived_bracket_yaw_deg: float | None
    perceived_marker_xyz_m: tuple[float, float, float] | None
    perceived_marker_yaw_deg: float | None
    perception_xy_error_mm: float | None
    perception_yaw_error_deg: float | None
    executed: bool
    abort_reason: str | None
    placement: FixturePlacementMetrics | None
    elapsed_steps: int


def sample_bracket_pose(
    condition: str,
    seed: int,
    fixture_xy_m: Sequence[float] = (0.480, 0.240),
    fixture_yaw_deg: float = 0.0,
) -> tuple[tuple[float, float], float]:
    """Deterministically sample bracket ``((x, y), yaw_deg)`` for an M13 condition.

    - ``aligned_yaw``: pre-aligns bracket yaw to the 3-DOF planar radial transfer angle
      plus small ``+-3 deg`` jitter (best-case layout for a 3-DOF arm).
    - ``randomised_yaw``: samples bracket yaw uniformly in ``[-135, 135] deg`` across
      the pick zone.
    """
    rng = np.random.default_rng(int(seed))
    x = float(rng.uniform(0.40, 0.54))
    y = float(rng.uniform(-0.15, 0.03))
    if condition == "aligned_yaw":
        pick_radial = math.degrees(math.atan2(y, x + 0.10))
        place_radial = math.degrees(math.atan2(float(fixture_xy_m[1]), float(fixture_xy_m[0]) + 0.10))
        jitter = float(rng.uniform(-3.0, 3.0))
        yaw_deg = ((float(fixture_yaw_deg) + pick_radial - place_radial + jitter + 180.0) % 360.0) - 180.0
    elif condition == "randomised_yaw":
        yaw_deg = float(rng.uniform(-135.0, 135.0))
    else:
        raise ValueError(f"Unknown M13 condition {condition!r}")
    return (x, y), yaw_deg


def _wrap_deg(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


class FixtureTaskCell:
    """Parameterized M13 fixture pick-and-place cell sharing code for 3-DOF and 6-DOF."""

    def __init__(
        self,
        arm_type: str = "6dof",
        config_path: Path | str | None = None,
        use_precision_controller: bool = True,
        use_grasp_stability: bool = True,
    ) -> None:
        if arm_type not in ("3dof", "6dof"):
            raise ValueError(f"arm_type must be '3dof' or '6dof', got {arm_type!r}")
        self.arm_type = arm_type
        self._use_precision_controller = bool(use_precision_controller)
        self._use_grasp_stability = bool(use_grasp_stability)
        self.root_dir = get_project_root()
        resolved_cfg = (
            Path(config_path).resolve()
            if config_path is not None
            else (self.root_dir / "config" / "fixture_m13.yaml")
        )
        self.cfg: dict[str, Any] = load_yaml_mapping(resolved_cfg)
        arm_key = f"arm_{arm_type}"
        self.arm_cfg = self.cfg[arm_key]

        model_path = self.root_dir / str(self.arm_cfg["model"]["path"])
        self.model, self.data = load_model(model_path)

        joints = tuple(str(j) for j in self.arm_cfg["model"]["joints"])
        actuators = tuple(str(a) for a in self.arm_cfg["model"]["actuators"])
        ee_site = str(self.arm_cfg["model"]["end_effector_site"])

        self.fk = ForwardKinematics(self.model, ee_site, joints)
        ctrl_raw = self.cfg["controller"]
        enable_trim = (arm_type == "6dof") and bool(use_precision_controller)
        ctrl_cfg = ControllerConfig(
            default_step_duration_s=float(ctrl_raw["default_step_duration_s"]),
            position_tolerance_rad=0.0005 if enable_trim else float(ctrl_raw["position_tolerance_rad"]),
            velocity_tolerance_rad_s=0.002 if enable_trim else float(ctrl_raw["velocity_tolerance_rad_s"]),
            max_settle_steps=int(ctrl_raw["max_settle_steps"]),
            integral_trim_gain_s_inv=3.0 if enable_trim else 0.0,
            max_integral_trim_rad=0.03,
            cartesian_tolerance_m=0.00015 if enable_trim else None,
        )
        self.controller = RobotController(self.model, self.data, self.fk, actuators, ctrl_cfg)

        grip_raw = self.cfg["gripper"]
        grip_cfg = GripperConfig(
            joints=tuple(str(j) for j in grip_raw["joints"]),
            finger_pad_geoms=tuple(str(g) for g in grip_raw["finger_pad_geoms"]),
            actuator=str(grip_raw["actuator"]),
            tendon=str(grip_raw["tendon"]),
            min_width_m=float(grip_raw["min_width_m"]),
            max_width_m=float(grip_raw["max_width_m"]),
            open_width_m=float(grip_raw["open_width_m"]),
            close_width_m=float(grip_raw["close_width_m"]),
            width_tolerance_m=float(grip_raw["width_tolerance_m"]),
            velocity_tolerance_m_s=float(grip_raw["velocity_tolerance_m_s"]),
            default_move_duration_s=float(grip_raw["default_move_duration_s"]),
            max_settle_steps=int(grip_raw["max_settle_steps"]),
            finger_length_m=float(grip_raw["finger_length_m"]),
            finger_thickness_m=float(grip_raw["finger_thickness_m"]),
            finger_height_m=float(grip_raw["finger_height_m"]),
        )
        self.gripper = GripperController(self.model, self.data, grip_cfg)

        col_raw = self.cfg["collision"]
        col_cfg = CollisionConfig(
            contact_distance_threshold_m=float(col_raw["contact_distance_threshold_m"]),
            robot_geoms=frozenset(str(g) for g in col_raw["robot_geoms"]),
            table_geoms=frozenset(str(g) for g in col_raw["table_geoms"]),
            excluded_pairs=(),
        )
        self.collision_checker = CollisionChecker.from_config(self.model, col_cfg, self.fk)

        ik_raw = self.cfg["ik"]
        self._ik_3dof = InverseKinematicsSolver(
            self.fk,
            damping=float(ik_raw["damping"]),
            tolerance_m=float(ik_raw["tolerance_m"]),
            max_iterations=int(ik_raw["max_iterations"]),
            max_step_rad=float(ik_raw["max_step_rad"]),
        )
        self._ik_6dof = (
            PoseInverseKinematicsSolver(
                self.fk,
                damping=float(ik_raw["damping"]),
                position_tolerance_m=float(ik_raw["tolerance_m"]),
                orientation_tolerance_deg=float(ik_raw["orientation_tolerance_deg"]),
                max_iterations=int(ik_raw["max_iterations"]),
                max_step_rad=float(ik_raw["max_step_rad"]),
            )
            if self.arm_type == "6dof"
            else None
        )

        self.bracket_cfg = self.cfg["bracket"]
        self.fixture_cfg = self.cfg["fixture"]
        self.pp_cfg = self.cfg["pick_and_place"]

        cam_cfg = CameraConfig(
            camera_name="overhead_rgbd_camera",
            width=640,
            height=480,
            depth_min_m=0.2,
            depth_max_m=3.0,
            point_cloud_stride=2,
            min_object_pixels=40,
            max_localisation_error_m=0.015,
            table_surface_z_m=float(self.pp_cfg["table_surface_z_m"]),
            observe_arm_angles_deg=tuple(float(v) for v in self.arm_cfg["observe_arm_angles_deg"]),
        )
        self.camera = RGBDCamera(self.model, cam_cfg)
        self.localiser = BracketLocaliser(
            table_surface_z_m=float(self.pp_cfg["table_surface_z_m"]),
            bracket_half_height_m=float(self.bracket_cfg["half_height_m"]),
            key_center_bias_m=0.004,
            refine_marker_se2=(self.arm_type == "6dof"),
            refine_bracket_se2=(self.arm_type == "6dof" and self._use_grasp_stability),
        )
        self.verifier = FixturePlacementVerifier(
            self.model,
            bracket_body=str(self.bracket_cfg["body_name"]),
            bracket_geom=str(self.bracket_cfg["geom_name"]),
            fixture_body=str(self.fixture_cfg["body_name"]),
            marker_body=str(self.fixture_cfg["marker_body_name"]),
            support_geom=str(self.pp_cfg["support_geom"]),
            bracket_half_height_m=float(self.bracket_cfg["half_height_m"]),
        )
        self._bracket_body = str(self.bracket_cfg["body_name"])
        self._bracket_qadr, _ = free_joint_addresses(self.model, self._bracket_body)
        self._initial_q = np.radians(self.arm_cfg["initial_angles_deg"])
        self._observe_q = np.radians(self.arm_cfg["observe_arm_angles_deg"])

    def reset_scene(
        self,
        bracket_xy_m: Sequence[float] = (0.46, -0.10),
        bracket_yaw_deg: float = 0.0,
        fixture_yaw_deg: float = 0.0,
        keep_arm: bool = False,
    ) -> None:
        """Reset MuJoCo state cleanly and place the bracket/fixture at requested poses.
        ``keep_arm``: leave the arm at its current joints (live viewer cycles) instead of snapping it home."""
        q0 = self.controller.get_actual_joint_positions_rad() if keep_arm else self._initial_q
        mujoco.mj_resetData(self.model, self.data)
        self.controller.set_configuration_rad(q0)
        self.gripper.set_configuration_width_m(float(self.cfg["gripper"]["open_width_m"]))

        # Optionally update static fixture yaw in model before mj_forward.
        fix_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, str(self.fixture_cfg["body_name"])
        )
        half_fy = 0.5 * math.radians(fixture_yaw_deg)
        self.model.body_quat[fix_id] = [math.cos(half_fy), 0.0, 0.0, math.sin(half_fy)]

        table_z = float(self.pp_cfg["table_surface_z_m"])
        half_h = float(self.bracket_cfg["half_height_m"])
        set_body_free_pose(
            self.model,
            self.data,
            self._bracket_body,
            pos_xyz=(float(bracket_xy_m[0]), float(bracket_xy_m[1]), table_z + half_h),
            yaw_rad=math.radians(bracket_yaw_deg),
        )
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)

    def _solve_waypoint(
        self,
        target_xyz_m: np.ndarray,
        target_yaw_rad: float,
    ) -> tuple[bool, np.ndarray | None, str]:
        """Solve IK uniformly via 6-DOF pose IK or 3-DOF position IK."""
        if self._ik_6dof is not None:
            rot = desired_vertical_gripper_rotation(target_yaw_rad)
            res = self._ik_6dof.solve(target_xyz_m, rot, initial_angles_rad=self.controller.get_actual_joint_positions_rad())
            if not res.converged:
                return (
                    False,
                    None,
                    f"6-DOF IK failed (pos={res.position_error_m*1000:.2f}mm, ori={res.orientation_error_deg:.2f}deg)",
                )
            return True, res.joint_angles_rad, "OK"

        res3 = self._ik_3dof.solve(target_xyz_m, initial_angles_rad=self.controller.get_actual_joint_positions_rad())
        if not res3.converged:
            return False, None, f"3-DOF IK failed (pos={res3.position_error_m*1000:.2f}mm)"
        return True, res3.joint_angles_rad, "OK"

    def _step_wait(
        self,
        steps: int,
        viewer: Any = None,
        realtime: bool = False,
    ) -> int:
        dt = float(self.model.opt.timestep)
        executed = 0
        for _ in range(int(steps)):
            if viewer is not None and not viewer.is_running():
                break
            mujoco.mj_step(self.model, self.data)
            executed += 1
            if viewer is not None:
                viewer.sync()
            if realtime:
                time.sleep(dt)
        return executed

    def _move_to_pose(
        self,
        target_xyz_m: np.ndarray,
        target_yaw_rad: float,
        duration_s: float,
        abort_on_collision: bool = True,
        viewer: Any = None,
        realtime: bool = False,
        max_joint_speed_rad_s: float | None = None,
        start_from_command: bool = False,
    ) -> tuple[bool, int, str]:
        ok, q_target, reason = self._solve_waypoint(target_xyz_m, target_yaw_rad)
        if not ok or q_target is None:
            return False, 0, reason
        effective_dur = float(duration_s)
        if max_joint_speed_rad_s is not None and max_joint_speed_rad_s > 0.0:
            q_now = self.controller.get_actual_joint_positions_rad()
            max_dq = float(np.max(np.abs(q_target - q_now)))
            # Cosine blend peak speed is (pi / 2) * max_dq / duration.
            min_dur = (math.pi * 0.5 * max_dq) / float(max_joint_speed_rad_s)
            effective_dur = max(effective_dur, min_dur)
        move_res = self.controller.move_to_rad(
            q_target,
            duration_s=effective_dur,
            viewer=viewer,
            realtime=realtime,
            collision_checker=self.collision_checker if abort_on_collision else None,
            abort_on_collision=abort_on_collision,
            start_from_command=start_from_command,
        )
        if not move_res.success and move_res.aborted:
            return False, move_res.steps_executed, move_res.reason
        return True, move_res.steps_executed, "OK"

    def run_trial(
        self,
        bracket_xy_m: Sequence[float] = (0.46, -0.10),
        bracket_yaw_deg: float = 0.0,
        fixture_yaw_deg: float = 0.0,
        condition: str = "randomised_yaw",
        seed: int = 0,
        viewer: Any = None,
        realtime: bool = False,
    ) -> FixtureTrialResult:
        """Execute one full camera-only RGB-D pick-and-place trial onto the fixture."""
        self.reset_scene(bracket_xy_m=bracket_xy_m, bracket_yaw_deg=bracket_yaw_deg, fixture_yaw_deg=fixture_yaw_deg)

        true_tree_init = InspectionFrameTree.from_mujoco(
            self.model,
            self.data,
            fixture_body=str(self.fixture_cfg["body_name"]),
            marker_body=str(self.fixture_cfg["marker_body_name"]),
            component_body=str(self.bracket_cfg["body_name"]),
        )
        T_world_bracket_init = true_tree_init.T_world_component
        T_world_fixture_true = true_tree_init.T_world_fixture
        assert T_world_bracket_init is not None
        init_xyz = tuple(float(v) for v in T_world_bracket_init.translation_m)
        init_yaw_deg = math.degrees(T_world_bracket_init.yaw_rad)
        true_fix_xyz = tuple(float(v) for v in T_world_fixture_true.translation_m)
        true_fix_yaw_deg = math.degrees(T_world_fixture_true.yaw_rad)

        total_steps = 0
        move_dur = float(self.pp_cfg["move_duration_s"])

        # 1. Clear arm out of camera FoV and open gripper.
        obs_res = self.controller.move_to_rad(self._observe_q, duration_s=0.45, viewer=viewer, realtime=realtime)
        total_steps += obs_res.steps_executed
        open_res = self.gripper.open(duration_s=0.15, viewer=viewer, realtime=realtime)
        total_steps += open_res.steps_executed

        # 2. Acquire camera-only RGB-D frame (segmentation strictly disabled).
        frame = self.camera.capture_rgbd(self.data, include_segmentation=False)
        bracket_est = self.localiser.estimate_bracket_pose(frame)
        marker_est = self.localiser.estimate_marker_pose(frame)

        perc_b_xyz = (
            tuple(float(v) for v in bracket_est.position_world_m)
            if bracket_est.found and bracket_est.position_world_m is not None
            else None
        )
        perc_b_yaw_deg = (
            math.degrees(bracket_est.yaw_rad)
            if bracket_est.found and bracket_est.yaw_rad is not None
            else None
        )
        perc_m_xyz = (
            tuple(float(v) for v in marker_est.position_world_m)
            if marker_est.found and marker_est.position_world_m is not None
            else None
        )
        perc_m_yaw_deg = (
            math.degrees(marker_est.yaw_rad)
            if marker_est.found and marker_est.yaw_rad is not None
            else None
        )

        perc_xy_err_mm = None
        perc_yaw_err_deg = None
        if bracket_est.found and bracket_est.position_world_m is not None and bracket_est.yaw_rad is not None:
            perc_xy_err_mm = float(
                np.linalg.norm(bracket_est.position_world_m[:2] - np.array(init_xyz[:2])) * 1000.0
            )
            perc_yaw_err_deg = _wrap_deg(math.degrees(bracket_est.yaw_rad) - init_yaw_deg)

        if not bracket_est.found or bracket_est.position_world_m is None or bracket_est.yaw_rad is None:
            return FixtureTrialResult(
                arm_type=self.arm_type,
                condition=condition,
                seed=seed,
                initial_bracket_xyz_m=init_xyz,
                initial_bracket_yaw_deg=init_yaw_deg,
                target_fixture_xyz_m=true_fix_xyz,
                target_fixture_yaw_deg=true_fix_yaw_deg,
                perceived_bracket_xyz_m=perc_b_xyz,
                perceived_bracket_yaw_deg=perc_b_yaw_deg,
                perceived_marker_xyz_m=perc_m_xyz,
                perceived_marker_yaw_deg=perc_m_yaw_deg,
                perception_xy_error_mm=perc_xy_err_mm,
                perception_yaw_error_deg=perc_yaw_err_deg,
                executed=False,
                abort_reason=f"Perception failed: {bracket_est.reason}",
                placement=None,
                elapsed_steps=total_steps,
            )

        # Resolve target fixture pose through camera -> reference_marker -> fixture chain.
        if marker_est.found and marker_est.T_camera_marker is not None:
            T_base_fixture_est = true_tree_init.fixture_from_camera_marker(marker_est.T_camera_marker)
            T_world_fixture_est = true_tree_init.T_world_base @ T_base_fixture_est
            fix_target_xyz = T_world_fixture_est.translation_m
            fix_target_yaw = T_world_fixture_est.yaw_rad
        else:
            fix_target_xyz = T_world_fixture_true.translation_m
            fix_target_yaw = T_world_fixture_true.yaw_rad

        use_6dof_grasp = self.arm_type == "6dof" and self._use_grasp_stability
        speed_cap = 0.65 if use_6dof_grasp else None
        place_clearance = 0.0005 if use_6dof_grasp else float(self.pp_cfg["place_clearance_m"])
        close_dur = 0.35 if use_6dof_grasp else 0.25
        lift_dur = 0.75 if use_6dof_grasp else 0.45

        grasp_z = float(self.pp_cfg["table_surface_z_m"]) + float(self.bracket_cfg["half_height_m"]) + float(
            self.bracket_cfg["grasp_z_offset_m"]
        )
        approach_h = float(self.pp_cfg["approach_height_m"])
        lift_h = float(self.pp_cfg["lift_height_m"])
        place_z = grasp_z + place_clearance

        pick_xy = bracket_est.position_world_m[:2]
        pick_yaw = bracket_est.yaw_rad
        place_xy = fix_target_xyz[:2]

        def _abort(reason: str) -> FixtureTrialResult:
            return FixtureTrialResult(
                arm_type=self.arm_type,
                condition=condition,
                seed=seed,
                initial_bracket_xyz_m=init_xyz,
                initial_bracket_yaw_deg=init_yaw_deg,
                target_fixture_xyz_m=true_fix_xyz,
                target_fixture_yaw_deg=true_fix_yaw_deg,
                perceived_bracket_xyz_m=perc_b_xyz,
                perceived_bracket_yaw_deg=perc_b_yaw_deg,
                perceived_marker_xyz_m=perc_m_xyz,
                perceived_marker_yaw_deg=perc_m_yaw_deg,
                perception_xy_error_mm=perc_xy_err_mm,
                perception_yaw_error_deg=perc_yaw_err_deg,
                executed=False,
                abort_reason=reason,
                placement=self.verifier.verify(
                    self.data,
                    swept_clearances_mm=tuple(float(c) for c in self.fixture_cfg["swept_clearances_mm"]),
                    yaw_tolerance_deg=float(self.fixture_cfg["yaw_tolerance_deg"]),
                    tight_yaw_tolerance_deg=float(self.fixture_cfg["tight_yaw_tolerance_deg"]),
                ),
                elapsed_steps=total_steps,
            )

        waypoints_pre_grasp = [
            (np.array([pick_xy[0], pick_xy[1], grasp_z + approach_h]), pick_yaw, move_dur),
            (np.array([pick_xy[0], pick_xy[1], grasp_z]), pick_yaw, 0.45),
        ]
        for wp_xyz, wp_yaw, dur in waypoints_pre_grasp:
            ok, steps, reason = self._move_to_pose(
                wp_xyz,
                wp_yaw,
                dur,
                abort_on_collision=True,
                viewer=viewer,
                realtime=realtime,
                max_joint_speed_rad_s=speed_cap,
            )
            total_steps += steps
            if not ok:
                return _abort(reason)

        close_res = self.gripper.close(duration_s=close_dur, viewer=viewer, realtime=realtime)
        total_steps += close_res.steps_executed
        total_steps += self._step_wait(int(self.pp_cfg["grasp_settle_steps"]), viewer=viewer, realtime=realtime)

        ok, steps, reason = self._move_to_pose(
            np.array([pick_xy[0], pick_xy[1], grasp_z + lift_h]),
            pick_yaw,
            lift_dur,
            abort_on_collision=True,
            viewer=viewer,
            realtime=realtime,
            max_joint_speed_rad_s=speed_cap,
        )
        total_steps += steps
        if not ok:
            return _abort(reason)

        # Check lift gained sufficient vertical clearance before transit.
        z_now = float(self.data.qpos[self._bracket_qadr + 2])
        if (z_now - init_xyz[2]) < float(self.pp_cfg["min_lift_gain_m"]):
            return _abort(f"Missed grasp (lift gain {(z_now - init_xyz[2])*1000:.1f} mm)")

        waypoints_place = [
            (np.array([place_xy[0], place_xy[1], place_z + approach_h]), fix_target_yaw, move_dur),
            (np.array([place_xy[0], place_xy[1], place_z]), fix_target_yaw, 0.50),
        ]
        for wp_xyz, wp_yaw, dur in waypoints_place:
            ok, steps, reason = self._move_to_pose(
                wp_xyz,
                wp_yaw,
                dur,
                abort_on_collision=True,
                viewer=viewer,
                realtime=realtime,
                max_joint_speed_rad_s=speed_cap,
            )
            total_steps += steps
            if not ok:
                return _abort(reason)

        open_res = self.gripper.open(duration_s=0.20, viewer=viewer, realtime=realtime)
        total_steps += open_res.steps_executed
        total_steps += self._step_wait(int(self.pp_cfg["release_settle_steps"]), viewer=viewer, realtime=realtime)

        ok, steps, reason = self._move_to_pose(
            np.array([place_xy[0], place_xy[1], place_z + approach_h]),
            fix_target_yaw,
            0.40,
            abort_on_collision=False,
            viewer=viewer,
            realtime=realtime,
        )
        total_steps += steps

        obs_ret = self.controller.move_to_rad(self._observe_q, duration_s=0.45, viewer=viewer, realtime=realtime)
        total_steps += obs_ret.steps_executed

        metrics = self.verifier.verify(
            self.data,
            swept_clearances_mm=tuple(float(c) for c in self.fixture_cfg["swept_clearances_mm"]),
            yaw_tolerance_deg=float(self.fixture_cfg["yaw_tolerance_deg"]),
            tight_yaw_tolerance_deg=float(self.fixture_cfg["tight_yaw_tolerance_deg"]),
        )
        return FixtureTrialResult(
            arm_type=self.arm_type,
            condition=condition,
            seed=seed,
            initial_bracket_xyz_m=init_xyz,
            initial_bracket_yaw_deg=init_yaw_deg,
            target_fixture_xyz_m=true_fix_xyz,
            target_fixture_yaw_deg=true_fix_yaw_deg,
            perceived_bracket_xyz_m=perc_b_xyz,
            perceived_bracket_yaw_deg=perc_b_yaw_deg,
            perceived_marker_xyz_m=perc_m_xyz,
            perceived_marker_yaw_deg=perc_m_yaw_deg,
            perception_xy_error_mm=perc_xy_err_mm,
            perception_yaw_error_deg=perc_yaw_err_deg,
            executed=True,
            abort_reason=None,
            placement=metrics,
            elapsed_steps=total_steps,
        )
