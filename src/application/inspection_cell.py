"""Application-level runner unifying perception, CNN inspection, verification, and bounded recovery."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
import time
from typing import Mapping

import mujoco
import numpy as np

from inspection import (
    DEFAULT_BIN_ZONES,
    DetectionValidationReport,
    DetectionValidator,
    InspectionRecord,
    InspectionRunSummary,
    RecoveryAttempt,
    ValidatedDetection,
)
from manipulation import (
    CollisionChecker,
    FaultConfig,
    FaultType,
    ForwardKinematics,
    GripperController,
    InverseKinematicsSolver,
    ObjectManager,
    PickAndPlaceExecutor,
    PickPlaceResult,
    PoseInverseKinematicsSolver,
    RobotController,
    load_model,
    load_simulation_config,
)
from perception import (
    ALL_WORLD_DEFECT_SPECS,
    DEFECT_SHAPES,
    RGBDCamera,
    apply_random_defect,
    load_perception_config,
    set_body_free_pose,
)
from perception.crack_inspector import CrackInspector, extract_component_crop
from perception.yolo_localisation import YOLOLocaliser, YOLOLocalisationResult
from recovery import (
    CombinedFaultScenario,
    PerceptionFaultConfig,
    PerceptionFaultType,
    RecoveryPolicy,
    apply_perception_fault,
)
from verification import (
    allocate_bin_slot,
    enforce_inspection_safety_policy,
    get_alternate_bin_slots,
)

logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_YOLO_WEIGHTS = _ROOT_DIR / "runs/segment/runs/segment/inspection_v1/weights/best.pt"

OBJECT_TO_CLASS: dict[str, str] = {
    "part_block": "block",
    "part_cylinder": "cylinder",
    "part_small_block": "small_block",
    "part_block_2": "block",
    "part_cylinder_2": "cylinder",
    "part_small_block_2": "small_block",
}

TABLE_X_RANGE = (0.34, 0.68)
TABLE_Y_RANGE = (-0.26, 0.08)
MIN_OBJECT_SEPARATION_M = 0.092


def randomise_world_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator,
) -> dict[str, str | None]:
    """Place all 6 dynamic parts in non-overlapping poses with 3 varied random defects."""
    placed_xy: list[tuple[float, float]] = []
    defective_flags = np.array([True, True, True, False, False, False], dtype=bool)
    rng.shuffle(defective_flags)

    defect_map: dict[str, str | None] = {}
    for spec, is_defective in zip(ALL_WORLD_DEFECT_SPECS, defective_flags, strict=True):
        for _ in range(300):
            x = float(rng.uniform(*TABLE_X_RANGE))
            y = float(rng.uniform(*TABLE_Y_RANGE))
            if all(np.hypot(x - px, y - py) >= MIN_OBJECT_SEPARATION_M for px, py in placed_xy):
                break
        else:
            raise RuntimeError(f"Failed to sample non-overlapping pose for {spec.body_name}")

        placed_xy.append((x, y))
        yaw = float(rng.uniform(-np.pi, np.pi))
        set_body_free_pose(model, data, spec.body_name, (x, y, spec.center_z_m), yaw)

        shape = str(rng.choice(DEFECT_SHAPES)) if is_defective else None
        defect_map[spec.body_name] = apply_random_defect(
            model,
            spec,
            rng,
            enabled=bool(is_defective),
            shape=shape,
        )

    mujoco.mj_forward(model, data)
    return defect_map


def _raw_detections_without_validation(
    results: list[YOLOLocalisationResult],
    allowed_classes: set[str] | None,
) -> DetectionValidationReport:
    """Pass raw YOLO detections directly (baseline behaviour without validation/bin filtering).

    Sorts valid detections spatially by ``(X, Y)`` to match ``DetectionValidator`` ordering
    so both baseline and proposed systems receive equivalent object ordering.
    """
    filtered = [
        res
        for res in results
        if res.valid
        and res.estimated_center_world_m is not None
        and (allowed_classes is None or res.class_name in allowed_classes)
    ]
    filtered.sort(
        key=lambda r: (
            float(r.estimated_center_world_m[0]),  # type: ignore[index]
            float(r.estimated_center_world_m[1]),  # type: ignore[index]
        )
    )
    accepted: list[ValidatedDetection] = []
    for idx, res in enumerate(filtered, start=1):
        accepted.append(
            ValidatedDetection(
                vision_id=f"raw_{idx:02d}_{res.class_name}",
                class_name=res.class_name,
                confidence=float(res.confidence),
                mask=res.mask,
                estimated_surface_world_m=np.asarray(res.estimated_surface_world_m, dtype=float),
                estimated_center_world_m=np.asarray(res.estimated_center_world_m, dtype=float),
                pixel_count=res.pixel_count,
                valid_depth_count=res.valid_depth_count,
            )
        )
    return DetectionValidationReport(accepted=tuple(accepted), rejected=())


class ReliableInspectionRunner:
    """Orchestrates vision-guided inspection, independent verification, and bounded recovery."""

    def __init__(
        self,
        localiser: YOLOLocaliser | None = None,
        inspector: CrackInspector | None = None,
        weights_path: Path = DEFAULT_YOLO_WEIGHTS,
        config_path: Path | str | None = None,
    ) -> None:
        self.config_path = Path(config_path).resolve() if config_path is not None else None
        self.sim_cfg = load_simulation_config(self.config_path)
        self.perc_cfg = load_perception_config(self.config_path)
        self.arm_type = "6dof" if len(self.sim_cfg.model.joints) >= 6 else "3dof"

        self.localiser = localiser or YOLOLocaliser(
            weights_path=weights_path,
            table_surface_z_m=self.perc_cfg.table_surface_z_m,
            confidence=0.25,
            device="mps",
            min_object_pixels=self.perc_cfg.min_object_pixels,
        )
        self.inspector = inspector or CrackInspector()
        self.validator = DetectionValidator(
            workspace_bounds=self.sim_cfg.workspace.task_bounds,
            table_surface_z_m=self.perc_cfg.table_surface_z_m,
            bin_zones=DEFAULT_BIN_ZONES,
            half_heights_m=self.localiser.half_heights_m,
            grasp_z_offsets_m={
                OBJECT_TO_CLASS[name]: spec.grasp_z_offset_m
                for name, spec in self.sim_cfg.objects.items()
                if name in OBJECT_TO_CLASS
            },
        )

    @staticmethod
    def _resolve_sim_body_for_verification(
        detection_xy: np.ndarray,
        objects: ObjectManager,
        class_name: str,
        candidate_bodies: list[str],
        excluded_bodies: set[str],
    ) -> str | None:
        """Simulator-only verifier hook matching a vision detection to a MuJoCo body.

        This identity is never fed back to perception or grasp coordinates.
        """
        available = [
            name
            for name in candidate_bodies
            if name not in excluded_bodies and OBJECT_TO_CLASS.get(name) == class_name
        ]
        if not available:
            return None
        return min(
            available,
            key=lambda n: float(np.linalg.norm(detection_xy - objects.get_pose(n).position_m[:2])),
        )

    @staticmethod
    def _format_grasp_evidence(res: PickPlaceResult | None) -> tuple[bool, str | None, str | None]:
        if res is None or res.grasp_verification is None:
            return False, None, res.reason if res else None
        gv = res.grasp_verification
        return gv.is_grasped, gv.state.value, gv.reason

    @staticmethod
    def _format_place_evidence(res: PickPlaceResult | None) -> tuple[bool, str | None, str | None]:
        if res is None or res.placement_verification is None:
            return False, None, res.reason if res else None
        pv = res.placement_verification
        return pv.outcome.value == "PLACEMENT_SUCCESS", pv.outcome.value, pv.reason

    def run_trial(
        self,
        trial_name: str = "inspection_trial",
        mode: str = "proposed",
        object_name: str | None = None,
        destination_xy: tuple[float, float] | None = None,
        randomise: bool = False,
        seed: int | None = None,
        fault_scenario: CombinedFaultScenario | None = None,
        policy: RecoveryPolicy | None = None,
        viewer: object | None = None,
        realtime: bool = False,
        defect_overrides: Mapping[str, str | None] | None = None,
        model: mujoco.MjModel | None = None,
        data: mujoco.MjData | None = None,
    ) -> InspectionRunSummary:
        """Execute one full seeded inspection trial in either ``baseline`` or ``proposed`` mode."""
        if mode not in ("baseline", "proposed"):
            raise ValueError(f"Unsupported mode: {mode}")

        active_policy = policy or (
            RecoveryPolicy(max_pick_retries=0, max_reobserve_attempts=0, enable_recovery=False)
            if mode == "baseline"
            else RecoveryPolicy()
        )
        scenario = fault_scenario or CombinedFaultScenario(name="nominal")
        t_start = time.perf_counter()

        target_names = [object_name] if object_name else list(OBJECT_TO_CLASS.keys())
        for name in target_names:
            if name not in OBJECT_TO_CLASS:
                raise ValueError(f"Unsupported object: {name}")
        allowed_classes = {OBJECT_TO_CLASS[n] for n in target_names} if object_name else None

        if model is None or data is None:
            model, data = load_model(self.sim_cfg.model.path)
        fk = ForwardKinematics(
            model, self.sim_cfg.model.end_effector_site, self.sim_cfg.model.joints
        )
        ik = InverseKinematicsSolver.from_config(fk, self.sim_cfg.ik)
        pose_ik = (
            PoseInverseKinematicsSolver.from_config(fk, self.sim_cfg.ik)
            if fk.num_joints >= 6
            else None
        )
        arm = RobotController(
            model, data, fk, self.sim_cfg.model.actuators, self.sim_cfg.controller
        )
        gripper = GripperController(model, data, self.sim_cfg.gripper)
        checker = CollisionChecker.from_config(model, self.sim_cfg.collision, fk)
        objects = ObjectManager(
            model,
            data,
            self.sim_cfg.objects,
            finger_pad_geoms=self.sim_cfg.gripper.finger_pad_geoms,
            support_geom=self.sim_cfg.pick_and_place.support_geom,
        )
        executor = PickAndPlaceExecutor(
            model=model,
            data=data,
            fk=fk,
            ik_solver=ik,
            arm_controller=arm,
            gripper=gripper,
            collision_checker=checker,
            objects=objects,
            config=self.sim_cfg.pick_and_place,
            pose_ik_solver=pose_ik,
            check_dynamic_obstacles=(fk.num_joints >= 6),
        )

        arm.set_configuration_deg(self.sim_cfg.simulation.initial_angles_deg)
        gripper.set_configuration_width_m(self.sim_cfg.gripper.open_width_m)

        rng = np.random.default_rng(seed)
        if randomise:
            defect_map = randomise_world_scene(model, data, rng)
            logger.info("Randomised scene defects (ground truth): %s", defect_map)
        if defect_overrides:
            for spec in ALL_WORLD_DEFECT_SPECS:
                if spec.body_name in defect_overrides:
                    shape = defect_overrides[spec.body_name]
                    apply_random_defect(
                        model,
                        spec,
                        rng,
                        enabled=shape is not None,
                        shape=shape,
                    )
            mujoco.mj_forward(model, data)

        dt = float(model.opt.timestep)
        observe_rad = np.radians(self.perc_cfg.observe_arm_angles_deg)
        # Live viewer only: stretch every free-space move so a human can follow it (1.0 = benchmark timing).
        ms = float(getattr(viewer, "motion_scale", 1.0)) if viewer is not None else 1.0
        if ms != 1.0:
            executor.config = dataclasses.replace(executor.config, move_duration_s=executor.config.move_duration_s * ms)

        def safe_return_to_pose(
            angles_rad: np.ndarray,
            release_held_on_table: bool = False,
        ) -> None:
            if release_held_on_table:
                safe_xy = (
                    self.sim_cfg.pick_and_place.default_destination_x_m,
                    self.sim_cfg.pick_and_place.default_destination_y_m,
                )
                safe_z = (
                    self.sim_cfg.pick_and_place.table_surface_z_m
                    + self.sim_cfg.pick_and_place.lift_height_m
                )
                drop_z = self.sim_cfg.pick_and_place.table_surface_z_m + 0.055
                ok_xy, _ = executor._move_ee_to(
                    [safe_xy[0], safe_xy[1], safe_z], 0.7 * ms, viewer, realtime
                )
                if ok_xy:
                    executor._move_ee_to(
                        [safe_xy[0], safe_xy[1], drop_z], 0.5 * ms, viewer, realtime
                    )
            gripper.open(viewer=viewer, realtime=realtime)
            res = arm.move_to_rad(
                angles_rad,
                duration_s=0.8 * ms,
                viewer=viewer,
                realtime=realtime,
                collision_checker=checker,
                abort_on_collision=True,
            )
            if not res.success:
                arm.set_configuration_rad(angles_rad)

        perception_faults_injected = 0
        manipulation_faults_injected = 0

        def observe_once(attempt_idx: int) -> tuple[np.ndarray, DetectionValidationReport]:
            nonlocal perception_faults_injected
            obs_move = arm.move_to_rad(
                observe_rad,
                duration_s=0.9 * ms,
                viewer=viewer,
                realtime=realtime,
                collision_checker=checker,
                abort_on_collision=True,
            )
            if not obs_move.success:
                raise RuntimeError(f"Failed to reach observation pose: {obs_move.reason}")

            for _ in range(25):
                mujoco.mj_step(model, data)
                if viewer is not None:
                    viewer.sync()
                    if realtime:
                        time.sleep(dt)

            with RGBDCamera(model, self.perc_cfg) as camera:
                frame = camera.capture_rgbd(data, include_segmentation=False)

            raw_results = sorted(
                self.localiser.localise(frame),
                key=lambda r: (
                    float(r.estimated_center_world_m[0])
                    if r.estimated_center_world_m is not None
                    else float("inf"),
                    float(r.estimated_center_world_m[1])
                    if r.estimated_center_world_m is not None
                    else float("inf"),
                ),
            )
            disturbed_results, disturbed_rgb, fault_applied = apply_perception_fault(
                raw_results,
                frame.rgb,
                scenario.perception_fault,
                observation_attempt=attempt_idx,
            )
            if fault_applied:
                perception_faults_injected += 1
            if mode == "proposed":
                report = self.validator.validate(disturbed_results, allowed_classes=allowed_classes)
            else:
                report = _raw_detections_without_validation(disturbed_results, allowed_classes)
            return disturbed_rgb, report

        bin_counts: dict[str, int] = {"PASS": 0, "DEFECT": 0, "UNCERTAIN": 0}
        occupied_bin_slots: dict[str, set[tuple[float, float]]] = {
            "PASS": set(),
            "DEFECT": set(),
            "UNCERTAIN": set(),
        }
        records: list[InspectionRecord] = []
        rejected_details: list[dict[str, object]] = []
        completed_sim_bodies: set[str] = set()
        handled_sim_bodies: set[str] = set()
        observation_attempts = 0
        total_detected = 0

        image_rgb, report = observe_once(observation_attempts)
        total_detected += len(report.accepted)
        rejected_details.extend(r.to_dict() for r in report.rejected)

        pending_detections: list[tuple[ValidatedDetection, bool]] = [
            (det, False) for det in report.accepted
        ]
        part_counter = 0

        # Allow one bounded verification glance if enabled (catches transient missed detections).
        reobserve_used = 0
        while True:
            if not pending_detections:
                if (
                    mode == "proposed"
                    and active_policy.enable_recovery
                    and reobserve_used < active_policy.max_reobserve_attempts
                    and len(handled_sim_bodies) < len(target_names)
                ):
                    reobserve_used += 1
                    observation_attempts += 1
                    image_rgb, rescan_report = observe_once(observation_attempts)
                    rejected_details.extend(r.to_dict() for r in rescan_report.rejected)
                    new_targets = [(det, True) for det in rescan_report.accepted]
                    if new_targets:
                        total_detected += len(new_targets)
                        pending_detections.extend(new_targets)
                        continue
                break

            det, from_reobserve = pending_detections.pop(0)
            part_t0 = time.perf_counter()
            all_class_bodies = [
                n for n, cls in OBJECT_TO_CLASS.items() if cls == det.class_name
            ]
            # First identify which physical MuJoCo body sits closest to this detection
            # across all bodies of that class so duplicate-class instances never cross-pair.
            nearest_body = self._resolve_sim_body_for_verification(
                det.estimated_center_world_m[:2],
                objects,
                det.class_name,
                all_class_bodies,
                handled_sim_bodies,
            )
            if object_name is not None and nearest_body is not None and nearest_body != object_name:
                # Single-object CLI/test run: skip sibling instances of the same class.
                continue

            sim_body = nearest_body if nearest_body in target_names else None

            if sim_body is None:
                # Baseline false-positive detection with no corresponding physical object on table.
                records.append(
                    InspectionRecord(
                        part_id=det.vision_id,
                        sim_body_name=None,
                        yolo_class=det.class_name,
                        yolo_confidence=det.confidence,
                        detected_xyz_m=tuple(float(v) for v in det.estimated_center_world_m),
                        inspection_decision="NOT_INSPECTED",
                        final_status="REJECTED_OR_INVALID_TARGET",
                        failure_reason="Spurious detection has no valid physical table part",
                        execution_time_s=time.perf_counter() - part_t0,
                    )
                )
                continue

            loc_err = float(
                np.linalg.norm(
                    det.estimated_center_world_m - objects.get_pose(sim_body).position_m
                )
            )
            crop_rgb = extract_component_crop(image_rgb, det.mask, padding_scale=1.5)
            cnn_res = self.inspector.inspect(crop_rgb)
            decision = enforce_inspection_safety_policy(
                cnn_res.decision,
                cnn_res.normal_probability,
                cnn_res.crack_probability,
                crack_threshold=self.inspector.crack_threshold,
                normal_min_probability=1.0 - self.inspector.normal_threshold,
            )

            if destination_xy is None:
                dest_bin_label = decision
                _, selected_xy = allocate_bin_slot(decision, bin_counts)
                if mode == "proposed":
                    all_alts = get_alternate_bin_slots(decision, selected_xy)
                    used = occupied_bin_slots.get(decision, set())
                    unoccupied_alts = tuple(s for s in all_alts if s not in used)
                    if selected_xy in used and unoccupied_alts:
                        selected_xy = unoccupied_alts[0]
                        unoccupied_alts = tuple(s for s in unoccupied_alts[1:] if s != selected_xy)
                    alt_dest_slots = unoccupied_alts
                else:
                    alt_dest_slots = ()
            else:
                dest_bin_label = "CUSTOM"
                selected_xy = destination_xy
                alt_dest_slots = ()

            inject_manip_fault = (
                scenario.manipulation_fault.fault_type != FaultType.NONE
                and part_counter == scenario.target_part_index
            )
            part_counter += 1

            recovery_history: list[RecoveryAttempt] = []
            if from_reobserve:
                recovery_history.append(
                    RecoveryAttempt(
                        attempt_number=1,
                        trigger_stage="DETECTION",
                        trigger_reason="Part missed on initial observation pass",
                        action_taken="reobserve_missed_detection",
                        recovered=False,
                        duration_s=0.0,
                    )
                )
            current_det = det
            attempt = 0
            pick_res: PickPlaceResult | None = None

            while True:
                active_fault = (
                    scenario.manipulation_fault
                    if (
                        inject_manip_fault
                        and (attempt == 0 or not scenario.transient_manipulation_fault)
                    )
                    else FaultConfig()
                )
                if active_fault.fault_type != FaultType.NONE:
                    manipulation_faults_injected += 1
                use_adaptive = mode == "proposed"
                pick_res = executor.execute(
                    object_name=sim_body,
                    destination_xy=selected_xy,
                    fault=active_fault,
                    viewer=viewer,
                    realtime=realtime,
                    estimated_object_xyz=current_det.estimated_center_world_m,
                    adaptive_approach_width=use_adaptive,
                    adaptive_placement=use_adaptive,
                    alternate_destinations_xy=alt_dest_slots,
                )

                if pick_res.success:
                    selected_xy = pick_res.destination_xy
                    if dest_bin_label in occupied_bin_slots:
                        occupied_bin_slots[dest_bin_label].add(
                            (round(selected_xy[0], 4), round(selected_xy[1], 4))
                        )
                    completed_sim_bodies.add(sim_body)
                    handled_sim_bodies.add(sim_body)
                    if recovery_history:
                        # Mark recovery attempts as succeeded once the part finishes cleanly.
                        last = recovery_history[-1]
                        recovery_history[-1] = RecoveryAttempt(
                            attempt_number=last.attempt_number,
                            trigger_stage=last.trigger_stage,
                            trigger_reason=last.trigger_reason,
                            action_taken=last.action_taken,
                            recovered=True,
                            duration_s=last.duration_s,
                        )
                    break

                if (
                    not active_policy.enable_recovery
                    or attempt >= active_policy.max_pick_retries
                ):
                    break

                # Bounded recovery: safely return to observation pose and re-localise.
                rec_t0 = time.perf_counter()
                attempt += 1
                observation_attempts += 1
                still_holding = bool(
                    pick_res.grasp_verification is not None
                    and pick_res.grasp_verification.is_grasped
                    and pick_res.failure_stage in ("TRANSPORT", "PLACE_DESCEND")
                )
                safe_return_to_pose(observe_rad, release_held_on_table=still_holding)
                image_rgb, rec_report = observe_once(observation_attempts)
                rejected_details.extend(r.to_dict() for r in rec_report.rejected)

                # Pick closest validated detection of the same class still near sim_body.
                body_xy = objects.get_pose(sim_body).position_m[:2]
                same_class = [
                    d
                    for d in rec_report.accepted
                    if d.class_name == det.class_name
                    and float(np.linalg.norm(d.estimated_center_world_m[:2] - body_xy)) <= 0.12
                ]
                if same_class:
                    next_det = min(
                        same_class,
                        key=lambda d: float(np.linalg.norm(d.estimated_center_world_m[:2] - body_xy)),
                    )
                    shift_m = float(
                        np.linalg.norm(
                            next_det.estimated_center_world_m[:2]
                            - current_det.estimated_center_world_m[:2]
                        )
                    )
                    unchanged_geometric_abort = (
                        pick_res.failure_stage == "APPROACH"
                        and shift_m <= 0.015
                        and (
                            pick_res.reason.startswith("IK failed")
                            or pick_res.reason.startswith("6D pose IK unreachable")
                            or pick_res.reason.startswith("Unsafe target rejected")
                        )
                    )
                    current_det = next_det
                    loc_err = float(
                        np.linalg.norm(
                            current_det.estimated_center_world_m
                            - objects.get_pose(sim_body).position_m
                        )
                    )
                    if unchanged_geometric_abort:
                        recovery_history.append(
                            RecoveryAttempt(
                                attempt_number=len(recovery_history) + 1,
                                trigger_stage=pick_res.failure_stage or "EXECUTION",
                                trigger_reason=pick_res.reason,
                                action_taken="unreachable_or_collision_safe_stop",
                                recovered=False,
                                duration_s=time.perf_counter() - rec_t0,
                            )
                        )
                        break
                    recovery_history.append(
                        RecoveryAttempt(
                            attempt_number=len(recovery_history) + 1,
                            trigger_stage=pick_res.failure_stage or "EXECUTION",
                            trigger_reason=pick_res.reason,
                            action_taken="safe_retreat_reobserve_and_retry",
                            recovered=False,
                            duration_s=time.perf_counter() - rec_t0,
                        )
                    )
                else:
                    recovery_history.append(
                        RecoveryAttempt(
                            attempt_number=len(recovery_history) + 1,
                            trigger_stage=pick_res.failure_stage or "EXECUTION",
                            trigger_reason=pick_res.reason,
                            action_taken="reobserve_lost_target_safe_stop",
                            recovered=False,
                            duration_s=time.perf_counter() - rec_t0,
                        )
                    )
                    break

            grasp_ok, grasp_state, grasp_evidence = self._format_grasp_evidence(pick_res)
            place_ok, place_outcome, place_evidence = self._format_place_evidence(pick_res)

            if pick_res is not None and pick_res.success:
                final_status = "RECOVERED_SUCCESS" if recovery_history else "SUCCESS"
                failure_reason = None
            else:
                handled_sim_bodies.add(sim_body)
                if mode == "proposed":
                    still_holding_final = bool(
                        pick_res is not None
                        and pick_res.grasp_verification is not None
                        and pick_res.grasp_verification.is_grasped
                        and pick_res.failure_stage in ("TRANSPORT", "PLACE_DESCEND")
                    )
                    safe_return_to_pose(
                        np.radians(self.sim_cfg.simulation.initial_angles_deg),
                        release_held_on_table=still_holding_final,
                    )
                final_status = "FAILED_SAFE_STOP"
                failure_reason = pick_res.reason if pick_res is not None else "Unknown execution failure"

            records.append(
                InspectionRecord(
                    part_id=det.vision_id,
                    sim_body_name=sim_body,
                    yolo_class=det.class_name,
                    yolo_confidence=det.confidence,
                    detected_xyz_m=tuple(float(v) for v in current_det.estimated_center_world_m),
                    localisation_error_m=loc_err,
                    normal_probability=cnn_res.normal_probability,
                    crack_probability=cnn_res.crack_probability,
                    inspection_decision=decision,
                    destination_label=dest_bin_label,
                    destination_xy=selected_xy,
                    grasp_verified=grasp_ok,
                    grasp_state=grasp_state,
                    grasp_evidence=grasp_evidence,
                    placement_verified=place_ok,
                    placement_outcome=place_outcome,
                    placement_evidence=place_evidence,
                    recovery_history=tuple(recovery_history),
                    final_status=final_status,
                    failure_reason=failure_reason,
                    execution_time_s=time.perf_counter() - part_t0,
                    pose_relaxation_used=bool(pick_res.pose_relaxation_used if pick_res is not None else False),
                    max_tilt_deg=float(pick_res.max_tilt_deg if pick_res is not None else 0.0),
                    pose_relaxation_events=tuple(pick_res.pose_relaxation_events if pick_res is not None else ()),
                )
            )

            if (
                final_status == "FAILED_SAFE_STOP"
                and active_policy.stop_cell_on_exhausted_part
            ):
                break

        succeeded = sum(1 for r in records if r.final_status in ("SUCCESS", "RECOVERED_SUCCESS"))
        recovered = sum(1 for r in records if r.final_status == "RECOVERED_SUCCESS")
        failed = len(records) - succeeded
        uncertain_routed = sum(
            1
            for r in records
            if r.inspection_decision == "UNCERTAIN" and r.destination_label == "UNCERTAIN"
        )
        recovery_attempted_events = sum(1 for r in records if len(r.recovery_history) > 0)
        recovery_succeeded_events = recovered

        # If a MISSED_DETECTION fault was injected and proposed re-observed yet did not recover
        # a missed target, still count the missed recovery opportunity explicitly.
        if (
            mode == "proposed"
            and active_policy.enable_recovery
            and scenario.perception_fault.fault_type == PerceptionFaultType.MISSED_DETECTION
            and perception_faults_injected > 0
            and not any(
                r.recovery_history and r.recovery_history[0].trigger_stage == "DETECTION"
                for r in records
            )
            and len(completed_sim_bodies) < len(target_names)
        ):
            recovery_attempted_events += 1

        return InspectionRunSummary(
            trial_name=trial_name,
            mode=mode,
            seed=seed,
            total_detected=total_detected,
            rejected_detections=len(rejected_details),
            total_processed=len(records),
            succeeded=succeeded,
            recovered=recovered,
            failed=failed,
            uncertain_routed=uncertain_routed,
            total_time_s=time.perf_counter() - t_start,
            records=tuple(records),
            rejected_details=tuple(rejected_details),
            perception_faults_injected=perception_faults_injected,
            manipulation_faults_injected=manipulation_faults_injected,
            recovery_attempted_events=recovery_attempted_events,
            recovery_succeeded_events=recovery_succeeded_events,
            arm_type=self.arm_type,
        )
