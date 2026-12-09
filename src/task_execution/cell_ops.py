"""Adapter exposing ``FixtureTaskCell`` primitives as ``FixtureOps`` for the M19 tree.

Mirrors the stage logic of ``FixtureTaskCell.run_trial`` (Phase C parameters).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from dataclasses import replace

from manipulation.compliance import CompliantInserter, ContactWrenchMonitor, InsertionConfig, SlipMonitor
from manipulation.qp_controller import QPControllerConfig, QPTaskController, workspace_box_barriers
from perception.frames import InspectionFrameTree
from perception.pose_filter import FixedLagInformationFilter
from task_execution.fixture_tree import Observation, TreeConfig


class CellOps:
    def __init__(
        self,
        cell: Any,
        bracket_xy_m=(0.46, -0.10),
        bracket_yaw_deg=0.0,
        fixture_yaw_deg=0.0,
        *,
        noise_mm: float = 0.0,
        noise_yaw_deg: float = 0.0,
        marker_offset_mm: float = 0.0,
        marker_offset_obs: int | None = None,
        seed: int = 0,
        lag: int | None = 8,
        insertion: InsertionConfig | None = None,
        place_offset_mm=(0.0, 0.0),
        workspace_m=((0.15, -0.35, 0.352), (0.70, 0.45, 0.60)),
        viewer=None,
        keep_arm: bool = False,
    ) -> None:
        """M20 injection knobs: ``noise_mm``/``noise_yaw_deg`` are the 1-sigma Gaussian sensor noise added
        to each bracket measurement (and declared in the measurement covariance); ``marker_offset_mm`` shifts the
        marker measurement for the first ``marker_offset_obs`` localisations (None = persistent drift).
        M21: passing ``insertion`` replaces the open-loop Place descent with the QP/CBF force-guarded insertion
        (``insertion.compliant=False`` = stiff baseline); ``place_offset_mm`` injects a fixture-localisation error."""
        self.cell = cell
        self.viewer = viewer  # optional MuJoCo viewer (or proxy): every stepping primitive syncs it
        self._noise_m = noise_mm / 1000.0
        self._noise_yaw = math.radians(noise_yaw_deg)
        self._marker_offset_m = marker_offset_mm / 1000.0
        self._marker_offset_obs = marker_offset_obs
        self._rng = np.random.default_rng(seed)
        self._filter = FixedLagInformationFilter(lag)
        self._n_localise = 0
        self.last_fit = None
        cell.reset_scene(bracket_xy_m=bracket_xy_m, bracket_yaw_deg=bracket_yaw_deg, fixture_yaw_deg=fixture_yaw_deg, keep_arm=keep_arm)
        c = cell
        self._tree0 = InspectionFrameTree.from_mujoco(
            c.model, c.data,
            fixture_body=str(c.fixture_cfg["body_name"]),
            marker_body=str(c.fixture_cfg["marker_body_name"]),
            component_body=str(c.bracket_cfg["body_name"]),
        )
        self._init_z = float(self._tree0.T_world_component.translation_m[2])
        self._bracket = None
        self._fix_xyz = None
        self._fix_yaw = 0.0
        p6 = c.arm_type == "6dof" and c._use_grasp_stability  # noqa: SLF001
        self._cap = 0.65 if p6 else None
        self._clr = 0.0005 if p6 else float(c.pp_cfg["place_clearance_m"])
        self._close = 0.35 if p6 else 0.25
        self._lift = 0.75 if p6 else 0.45
        self._ins_cfg = insertion
        self._place_offset = np.asarray(place_offset_mm, dtype=float) / 1000.0
        self._workspace = workspace_m
        self.insertion = None  # last InsertionResult
        self._after_qp = False  # next position-controlled move continues from the QP's last command (no setpoint step)
        # M22 live-fault state (all inert unless set through the methods below) + telemetry sample hook
        self.sample_hook = None  # callable(dict) per insertion tick: t, fz, fxy, slip_mm, h_min
        self.slip_pending_mm = 0.0
        self.occlude_pending = 0
        self._base = (self._noise_m, self._marker_offset_m, self._marker_offset_obs, self._place_offset.copy(), insertion)
        self._grasp_z = float(c.pp_cfg["table_surface_z_m"]) + float(c.bracket_cfg["half_height_m"]) + float(
            c.bracket_cfg["grasp_z_offset_m"]
        )

    # ---- M22 live fault hooks (nominal path untouched while unused) ----
    def set_noise(self, mm: float) -> None:
        self._noise_m = float(mm) / 1000.0

    def set_marker_drift(self, mm: float) -> None:
        self._marker_offset_m, self._marker_offset_obs = float(mm) / 1000.0, None

    def occlude(self, n_obs: int) -> None:
        """Next ``n_obs`` localisations see nothing."""
        self.occlude_pending = int(n_obs)

    def arm_slip(self, mm: float) -> None:
        """One-shot in-hand slip applied to the part early in the next insertion."""
        self.slip_pending_mm = float(mm)

    def set_jam(self, on: bool, offset_mm: float = 7.0, f_abort_n: float = 3.0) -> None:
        """Jam = fixture obstruction: 7 mm lateral error on the rails plus a tight force limit (needs insertion mode)."""
        if on:
            self._place_offset = np.array([0.0, offset_mm / 1000.0])
            if self._ins_cfg is not None:
                self._ins_cfg = replace(self._ins_cfg, f_abort_n=float(f_abort_n))
        else:
            self._place_offset, self._ins_cfg = self._base[3].copy(), self._base[4]

    def clear_faults(self) -> None:
        self._noise_m, self._marker_offset_m, self._marker_offset_obs = self._base[:3]
        self.slip_pending_mm, self.occlude_pending = 0.0, 0
        self.set_jam(False)

    def _scale(self) -> float:
        return float(getattr(self.viewer, "motion_scale", 1.0)) if self.viewer is not None else 1.0

    def _beat(self, seconds: float) -> None:
        """Viewer-only pause at a phase boundary (no physics, no effect headless)."""
        if self.viewer is not None and hasattr(self.viewer, "dwell"):
            self.viewer.dwell(seconds)

    def _to_observe(self, dur: float = 0.45) -> None:
        q = self.cell._observe_q  # noqa: SLF001
        if self.viewer is not None:  # speed-capped, eased joint move: no 0.45 s whip across the cell
            dq = float(np.max(np.abs(np.asarray(q) - self.cell.controller.get_actual_joint_positions_rad())))
            dur = max(dur * self._scale(), math.pi * 0.5 * dq / 0.65)
        self.cell.controller.move_to_rad(q, duration_s=dur, viewer=self.viewer)

    def _mv(self, xyz, yaw, dur, collide=True):
        ok, _, reason = self.cell._move_to_pose(  # noqa: SLF001
            np.array(xyz), yaw, dur * self._scale(), abort_on_collision=collide, max_joint_speed_rad_s=self._cap, viewer=self.viewer,
            start_from_command=self._after_qp,
        )
        self._after_qp = False  # only the first move after a QP phase needs the hand-over
        return ok, reason

    def observe(self) -> None:
        self._to_observe()
        self.cell.gripper.open(duration_s=0.15, viewer=self.viewer)
        self._beat(0.8)

    @property
    def clearance_budget_mm(self) -> float:
        return self._clr * 1000.0

    def tree_config(self, **overrides) -> TreeConfig:
        """TreeConfig whose sigma gate equals the placement clearance budget (override via kwargs)."""
        return TreeConfig(**{"max_sigma_mm": self.clearance_budget_mm, **overrides})

    def _marker_residual_mm(self, m) -> float | None:
        """Planar distance between measured marker and the calibrated ``T_world_fixture @ T_fixture_marker``."""
        if not (m.found and m.position_world_m is not None):
            return None
        expected = (self._tree0.T_world_fixture @ self._tree0.T_fixture_marker).translation_m[:2]
        off = self._marker_offset_m if (self._marker_offset_obs is None or self._n_localise <= self._marker_offset_obs) else 0.0
        return float(np.linalg.norm(m.position_world_m[:2] + np.array([off, 0.0]) - expected)) * 1000.0

    def localise(self) -> Observation:
        c = self.cell
        if self.occlude_pending > 0:
            self.occlude_pending -= 1
            return Observation(False)
        self._beat(1.0)  # camera exposure / perception
        frame = c.camera.capture_rgbd(c.data, include_segmentation=False)
        b = c.localiser.estimate_bracket_pose(frame)
        m = c.localiser.estimate_marker_pose(frame)
        if not (b.found and b.position_world_m is not None and b.yaw_rad is not None):
            return Observation(False)
        self._n_localise += 1
        xy, yaw = b.position_world_m[:2].copy(), float(b.yaw_rad)
        sigma_mm = None
        fit = b.fit
        self.last_fit = fit
        sensor = np.diag([self._noise_m**2, self._noise_m**2, self._noise_yaw**2])
        noisy = self._noise_m > 0.0 or self._noise_yaw > 0.0
        if noisy:
            xy = xy + self._rng.normal(0.0, self._noise_m, 2)
            yaw = yaw + float(self._rng.normal(0.0, self._noise_yaw))
        if fit is not None and np.all(np.isfinite(fit.cov)):
            R = fit.cov + sensor
        elif noisy:
            R = sensor + np.diag([1e-8, 1e-8, 1e-8])
        else:
            R = None
        if R is not None:
            xy, yaw, P = self._filter.update(xy, yaw, R)
            sigma_mm = self._filter.sigma_xy_mm(P)
            b = replace(b, position_world_m=np.array([xy[0], xy[1], b.position_world_m[2]]), yaw_rad=yaw)
        self._bracket = b
        if m.found and m.T_camera_marker is not None:
            T = self._tree0.T_world_base @ self._tree0.fixture_from_camera_marker(m.T_camera_marker)
        else:
            T = self._tree0.T_world_fixture
        self._fix_xyz, self._fix_yaw = T.translation_m, T.yaw_rad
        self._beat(1.0)  # show the result before the arm moves
        return Observation(True, sigma_mm, self._marker_residual_mm(m), self._filter.n)

    def grasp(self) -> tuple[bool, str]:
        c, b = self.cell, self._bracket
        xy, yaw = b.position_world_m[:2], b.yaw_rad
        pp = c.pp_cfg
        for z, dur in ((self._grasp_z + float(pp["approach_height_m"]), float(pp["move_duration_s"])), (self._grasp_z, 0.45)):
            ok, reason = self._mv([xy[0], xy[1], z], yaw, dur)
            if not ok:
                return False, reason
        c.gripper.close(duration_s=self._close, viewer=self.viewer)
        c._step_wait(int(pp["grasp_settle_steps"]), viewer=self.viewer)  # noqa: SLF001
        self._beat(0.5)
        ok, reason = self._mv([xy[0], xy[1], self._grasp_z + float(pp["lift_height_m"])], yaw, self._lift)
        if not ok:
            return False, reason
        gain = float(c.data.qpos[c._bracket_qadr + 2]) - self._init_z  # noqa: SLF001
        if gain < float(pp["min_lift_gain_m"]):
            return False, f"Missed grasp (lift gain {gain * 1000:.1f} mm)"
        self._beat(0.5)
        return True, ""

    def transit(self) -> tuple[bool, str]:
        pp = self.cell.pp_cfg
        x, y = self._fix_xyz[:2]
        r = self._mv([x, y, self._grasp_z + self._clr + float(pp["approach_height_m"])], self._fix_yaw, float(pp["move_duration_s"]))
        self._beat(0.5)
        return r

    def place(self) -> tuple[bool, str]:
        if self._ins_cfg is None:
            return self._place_open_loop()
        return self._place_compliant()

    def _place_open_loop(self) -> tuple[bool, str]:
        c = self.cell
        x, y = self._fix_xyz[:2]
        ok, reason = self._mv([x, y, self._grasp_z + self._clr], self._fix_yaw, 0.50)
        if not ok:
            return False, reason
        return self._release_and_leave(x, y)

    def _release_and_leave(self, x, y) -> tuple[bool, str]:
        c = self.cell
        c.gripper.open(duration_s=0.20, viewer=self.viewer)
        c._step_wait(int(c.pp_cfg["release_settle_steps"]), viewer=self.viewer)  # noqa: SLF001
        self._mv([x, y, self._grasp_z + self._clr + float(c.pp_cfg["approach_height_m"])], self._fix_yaw, 0.40, collide=False)
        self._to_observe()
        return True, ""

    _FIXTURE_GEOMS = ("fixture_rail_left", "fixture_rail_right", "fixture_rail_back", "fixture_rail_front_pos", "fixture_rail_front_neg")

    def _qp(self) -> QPTaskController:
        c = self.cell
        lo, hi = self._workspace
        return QPTaskController(c.controller, workspace_box_barriers(lo, hi), QPControllerConfig(
            dq_max_rad_s=self._cap or 1.0), viewer=self.viewer)

    def _place_compliant(self) -> tuple[bool, str]:
        """Hover over the (offset) fixture target, then force-guarded QP descent (M21)."""
        c = self.cell
        x, y = self._fix_xyz[:2] + self._place_offset
        seat_z = self._grasp_z + self._clr
        ok, reason = self._mv([x, y, seat_z + 0.014], self._fix_yaw, 0.50)
        if not ok:
            return False, reason
        self._beat(0.5)  # aligned over the fixture, before the force-guarded insertion
        qp = self._qp()
        wm = ContactWrenchMonitor(c.model, c.data, str(c.bracket_cfg["body_name"]), self._FIXTURE_GEOMS)
        sm = SlipMonitor(c.model, c.data, c.fk.site_name, str(c.bracket_cfg["body_name"]))
        def _tick(t):
            if self.slip_pending_mm and t > 0.1:
                c.data.qpos[c._bracket_qadr] += self.slip_pending_mm / 1000.0  # noqa: SLF001
                self.slip_pending_mm = 0.0
            if self.sample_hook is not None:
                w = wm.read()
                self.sample_hook({"t": t, "fz": w.fz, "fxy": w.lateral, "slip_mm": sm.residual()[0], "h_min": qp.min_h})
            if self.insertion_hook is not None:
                self.insertion_hook(t)

        ins = CompliantInserter(qp, wm, sm, self._ins_cfg, on_step=_tick)
        self.insertion = res = ins.run(qp.tip(), [x, y, seat_z], self._fix_yaw)
        self._after_qp = True
        if not res.success:
            tip = qp.tip()
            qp.move_to([tip[0], tip[1], tip[2] + 0.04], self._fix_yaw, continue_command=True)  # retract while still holding, no setpoint snap
            return False, res.reason
        return self._release_and_leave(x, y)

    insertion_hook = None  # test hook: callable(sim_time) invoked every insertion tick

    def verify(self) -> tuple[bool, str]:
        c = self.cell
        self.metrics = c.verifier.verify(
            c.data,
            swept_clearances_mm=tuple(float(v) for v in c.fixture_cfg["swept_clearances_mm"]),
            yaw_tolerance_deg=float(c.fixture_cfg["yaw_tolerance_deg"]),
            tight_yaw_tolerance_deg=float(c.fixture_cfg["tight_yaw_tolerance_deg"]),
        )
        ok = bool(self.metrics.clearance_pass.get("5.0mm", False))
        self._beat(1.5)  # keep the completed (or failed) placement on screen
        return ok, "" if ok else "placement outside 5.0 mm gate"

    def put_back(self) -> None:
        """Slip recovery: return the part to its pick spot (not onto the fixture), release and retreat."""
        b = self._bracket
        x, y = b.position_world_m[:2]
        hover = self._grasp_z + float(self.cell.pp_cfg["approach_height_m"])
        self._mv([x, y, hover], b.yaw_rad, 2.0, collide=False)
        self._mv([x, y, self._grasp_z + 0.001], b.yaw_rad, 0.6)
        self.cell.gripper.open(duration_s=0.2, viewer=self.viewer)
        self._mv([x, y, hover], b.yaw_rad, 0.8, collide=False)  # lift clear before the low observe sweep can push the part
        self.release_and_retreat()

    def release_and_retreat(self) -> None:
        self._filter.reset()  # bracket moved: stale measurements must not be fused
        self.cell.gripper.open(duration_s=0.15, viewer=self.viewer)
        self.observe()

    def recalibrate(self) -> bool:
        """Re-zero the estimator (drop fused history). The calibrated reference is NOT updated, so
        persistent marker drift still fails the next gate and ends in safe-stop."""
        self._filter.reset()
        return True

    def safe_halt(self) -> None:
        """Freeze. A part that is currently lifted off its support stays gripped (opening would drop it from
        height: a fast, uncontrolled component motion); an unloaded gripper is opened as before."""
        c = self.cell
        lifted = float(c.data.qpos[c._bracket_qadr + 2]) - self._init_z > 0.004  # noqa: SLF001
        if not lifted:
            c.gripper.open(duration_s=0.15, viewer=self.viewer)
