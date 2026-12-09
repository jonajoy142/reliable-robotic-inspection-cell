"""Camera-only RGB-D pose estimation for machined bracket and reference marker (M13)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from perception.back_projection import backproject_to_world
from perception.camera import RGBDFrame
from perception.frames import TransformSE3, yaw_to_rotation_matrix


@dataclass(frozen=True)
class Se2Fit:
    """Gauss-Newton SE(2) fit result with first-order uncertainty (M20).

    ``cov`` is ``sigma_r^2 (J^T J)^-1`` over ``[x_m, y_m, yaw_rad]``; ``sigma_r^2 = r.r / (m - 3)``.
    ``accepted`` is False when the fit was rejected (bounds) and the initial guess returned.
    """

    xy_m: np.ndarray
    yaw_rad: float
    cov: np.ndarray
    sigma_r: float
    residual_rms: float
    n_residuals: int
    accepted: bool

    @property
    def sigma_xy_mm(self) -> float:
        """Worst-axis 1-sigma planar position uncertainty in mm (sqrt of max eigenvalue)."""
        return 1000.0 * math.sqrt(max(float(np.linalg.eigvalsh(self.cov[:2, :2])[-1]), 0.0))


@dataclass(frozen=True)
class BracketPoseEstimate:
    """RGB-D pose estimate of ``machined_bracket`` in world coordinates."""

    found: bool
    position_world_m: np.ndarray | None
    yaw_rad: float | None
    datum_detected: bool
    pixel_count: int
    datum_pixel_count: int
    reason: str
    fit: Se2Fit | None = None


@dataclass(frozen=True)
class MarkerPoseEstimate:
    """RGB-D pose estimate of ``reference_marker`` in world and camera frames."""

    found: bool
    position_world_m: np.ndarray | None
    yaw_rad: float | None
    T_camera_marker: TransformSE3 | None
    pixel_count: int
    reason: str
    fit: Se2Fit | None = None


def _mask_pixels_to_world(
    mask: np.ndarray,
    frame: RGBDFrame,
) -> np.ndarray:
    """Back-project boolean mask pixels with finite depth into world XYZ (m)."""
    vs, us = np.nonzero(mask)
    if us.size == 0:
        return np.zeros((0, 3), dtype=float)
    uv = np.column_stack((us.astype(float), vs.astype(float)))
    depths = frame.depth_m[vs, us]
    pts_world, _ = backproject_to_world(uv, depths, frame.intrinsics, frame.extrinsics)
    return pts_world


def _principal_xy_axis(points_xy: np.ndarray) -> np.ndarray:
    """Return unit major-axis direction vector in XY via 2D PCA."""
    centered = points_xy - np.mean(points_xy, axis=0)
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))].astype(float)
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm > 1e-12 else np.array([1.0, 0.0], dtype=float)


class BracketLocaliser:
    """Estimates bracket and fiducial marker 4-DOF poses strictly from RGB-D images.

    No simulator ground-truth poses or segmentation IDs are consulted.
    """

    def __init__(
        self,
        table_surface_z_m: float = 0.350,
        bracket_half_height_m: float = 0.016,
        key_center_bias_m: float = 0.004,
        refine_marker_se2: bool = True,
        refine_bracket_se2: bool = False,
    ) -> None:
        self.table_surface_z_m = float(table_surface_z_m)
        self.bracket_half_height_m = float(bracket_half_height_m)
        self.key_center_bias_m = float(key_center_bias_m)
        self.refine_marker_se2 = bool(refine_marker_se2)
        self.refine_bracket_se2 = bool(refine_bracket_se2)

    def estimate_bracket_pose(
        self,
        frame: RGBDFrame,
        min_pixels: int = 40,
    ) -> BracketPoseEstimate:
        """Estimate upright bracket ``[x, y, z, yaw_rad]`` from RGB and depth."""
        rgb = frame.rgb.astype(np.int16)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        valid = frame.valid_mask & np.isfinite(frame.depth_m) & (frame.depth_m > 0.1)

        copper_mask = (
            valid
            & (r >= 95)
            & ((r - b) >= 45)
            & ((r - g) >= 20)
            & ((g - b) >= 10)
        )
        copper_pts = _mask_pixels_to_world(copper_mask, frame)
        z_min_bracket = self.table_surface_z_m + 0.012
        z_max_bracket = self.table_surface_z_m + 0.055
        if copper_pts.shape[0] > 0:
            height_keep = (copper_pts[:, 2] >= z_min_bracket) & (copper_pts[:, 2] <= z_max_bracket)
            copper_pts = copper_pts[height_keep]

        if copper_pts.shape[0] < min_pixels:
            return BracketPoseEstimate(
                found=False,
                position_world_m=None,
                yaw_rad=None,
                datum_detected=False,
                pixel_count=int(copper_pts.shape[0]),
                datum_pixel_count=0,
                reason=f"Insufficient copper pixels at bracket height ({copper_pts.shape[0]} < {min_pixels})",
            )

        # Isolate points around the bracket's top surface to avoid side-wall bias.
        z_top = float(np.percentile(copper_pts[:, 2], 95))
        top_pts = copper_pts[copper_pts[:, 2] >= (z_top - 0.006)]
        if top_pts.shape[0] < 25:
            top_pts = copper_pts
        body_xy = np.median(top_pts[:, :2], axis=0)

        # Detect blue directional datum dot on the +X key top near copper centroid.
        datum_mask = (
            valid
            & (b >= 90)
            & ((b - r) >= 40)
            & ((b - g) >= 15)
        )
        datum_pts = _mask_pixels_to_world(datum_mask, frame)
        if datum_pts.shape[0] > 0:
            d_xy = np.linalg.norm(datum_pts[:, :2] - body_xy, axis=1)
            d_z = np.abs(datum_pts[:, 2] - z_top)
            datum_pts = datum_pts[(d_xy <= 0.042) & (d_z <= 0.006)]

        all_top_pts = (
            np.vstack((top_pts, datum_pts)) if datum_pts.shape[0] > 0 else top_pts
        )
        axis = _principal_xy_axis(all_top_pts[:, :2])

        datum_detected = datum_pts.shape[0] >= 3
        if datum_detected:
            datum_xy = np.median(datum_pts[:, :2], axis=0)
            if float(np.dot(axis, datum_xy - body_xy)) < 0.0:
                axis = -axis
        yaw_rad = math.atan2(float(axis[1]), float(axis[0]))

        # Project top points onto local bracket axes to remove the +X key midpoint offset.
        long_axis = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=float)
        lat_axis = np.array([-long_axis[1], long_axis[0]], dtype=float)
        mean_xy = np.mean(all_top_pts[:, :2], axis=0)
        rel_xy = all_top_pts[:, :2] - mean_xy
        u_proj = rel_xy @ long_axis
        v_proj = rel_xy @ lat_axis
        u_mid = 0.5 * (float(np.percentile(u_proj, 1.0)) + float(np.percentile(u_proj, 99.0)))
        v_mid = 0.5 * (float(np.percentile(v_proj, 2.0)) + float(np.percentile(v_proj, 98.0)))

        est_xy = mean_xy + (u_mid - self.key_center_bias_m) * long_axis + v_mid * lat_axis
        fit: Se2Fit | None = None
        if self.refine_bracket_se2 and datum_detected:
            fit = self._refine_bracket_pose_se2(
                frame=frame,
                init_xy=est_xy,
                init_yaw=yaw_rad,
                surface_z_m=z_top,
            )
            est_xy, yaw_rad = fit.xy_m, fit.yaw_rad
        est_z = float(np.median(all_top_pts[:, 2])) - self.bracket_half_height_m
        est_xyz = np.array([float(est_xy[0]), float(est_xy[1]), est_z], dtype=float)

        return BracketPoseEstimate(
            found=True,
            position_world_m=est_xyz,
            yaw_rad=yaw_rad,
            datum_detected=datum_detected,
            pixel_count=int(copper_pts.shape[0]),
            datum_pixel_count=int(datum_pts.shape[0]),
            fit=fit,
            reason=(
                "RGB-D bracket pose estimated (SE2 refined)"
                if (self.refine_bracket_se2 and datum_detected)
                else (
                    "RGB-D bracket pose estimated"
                    if datum_detected
                    else "Bracket estimated without datum dot"
                )
            ),
        )

    def estimate_marker_pose(
        self,
        frame: RGBDFrame,
        min_white_pixels: int = 80,
    ) -> MarkerPoseEstimate:
        """Estimate ``reference_marker`` world XYZ/yaw and ``T_camera_marker``."""
        rgb = frame.rgb.astype(np.int16)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        valid = frame.valid_mask & np.isfinite(frame.depth_m) & (frame.depth_m > 0.1)

        white_mask = valid & (r >= 180) & (g >= 180) & (b >= 180) & (chroma <= 40)
        white_pts = _mask_pixels_to_world(white_mask, frame)
        z_lo = self.table_surface_z_m - 0.006
        z_hi = self.table_surface_z_m + 0.012
        if white_pts.shape[0] > 0:
            white_pts = white_pts[(white_pts[:, 2] >= z_lo) & (white_pts[:, 2] <= z_hi)]
        if white_pts.shape[0] < min_white_pixels:
            return MarkerPoseEstimate(
                found=False,
                position_world_m=None,
                yaw_rad=None,
                T_camera_marker=None,
                pixel_count=int(white_pts.shape[0]),
                reason=f"Insufficient white marker pixels ({white_pts.shape[0]} < {min_white_pixels})",
            )

        white_med = np.median(white_pts[:, :2], axis=0)
        white_pts = white_pts[np.linalg.norm(white_pts[:, :2] - white_med, axis=1) <= 0.055]

        green_mask = valid & (g >= 115) & ((g - r) >= 40) & ((g - b) >= 25)
        green_pts = _mask_pixels_to_world(green_mask, frame)
        if green_pts.shape[0] > 0:
            green_pts = green_pts[
                (green_pts[:, 2] >= z_lo)
                & (green_pts[:, 2] <= z_hi)
                & (np.linalg.norm(green_pts[:, :2] - white_med, axis=1) <= 0.050)
            ]

        if green_pts.shape[0] < 10:
            return MarkerPoseEstimate(
                found=False,
                position_world_m=None,
                yaw_rad=None,
                T_camera_marker=None,
                pixel_count=int(white_pts.shape[0]),
                reason="Green orientation pads not detected on reference marker",
            )

        # Split green pads into the two spatial clusters (larger is +X marker_dir_pad).
        g_xy = green_pts[:, :2]
        seed_a = g_xy[0]
        dist_a = np.linalg.norm(g_xy - seed_a, axis=1)
        seed_b = g_xy[int(np.argmax(dist_a))]
        for _ in range(4):
            to_a = np.linalg.norm(g_xy - seed_a, axis=1)
            to_b = np.linalg.norm(g_xy - seed_b, axis=1)
            in_a = to_a <= to_b
            if np.any(in_a):
                seed_a = np.mean(g_xy[in_a], axis=0)
            if np.any(~in_a):
                seed_b = np.mean(g_xy[~in_a], axis=0)
        in_a = np.linalg.norm(g_xy - seed_a, axis=1) <= np.linalg.norm(g_xy - seed_b, axis=1)
        dir_pad_xy = seed_a if int(np.sum(in_a)) >= int(np.sum(~in_a)) else seed_b

        plate_pts = np.vstack((white_pts, green_pts))
        plate_center_xy = 0.5 * (
            np.percentile(plate_pts[:, :2], 1.0, axis=0)
            + np.percentile(plate_pts[:, :2], 99.0, axis=0)
        )
        # Iterate center projection along estimated yaw to avoid diagonal box skew.
        direction = dir_pad_xy - plate_center_xy
        yaw_rad = math.atan2(float(direction[1]), float(direction[0]))
        x_ax = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=float)
        y_ax = np.array([-x_ax[1], x_ax[0]], dtype=float)
        rel = plate_pts[:, :2] - plate_center_xy
        u_mid = 0.5 * (float(np.percentile(rel @ x_ax, 1.0)) + float(np.percentile(rel @ x_ax, 99.0)))
        v_mid = 0.5 * (float(np.percentile(rel @ y_ax, 1.0)) + float(np.percentile(rel @ y_ax, 99.0)))
        est_xy = plate_center_xy + u_mid * x_ax + v_mid * y_ax

        refined_dir = dir_pad_xy - est_xy
        yaw_rad = math.atan2(float(refined_dir[1]), float(refined_dir[0]))
        fit: Se2Fit | None = None
        if self.refine_marker_se2:
            z_surf = float(np.median(white_pts[:, 2]))
            fit = self._refine_marker_pose_se2(
                frame=frame,
                init_xy=est_xy,
                init_yaw=yaw_rad,
                surface_z_m=z_surf,
            )
            est_xy, yaw_rad = fit.xy_m, fit.yaw_rad
        est_z = self.table_surface_z_m + 0.001
        est_xyz = np.array([float(est_xy[0]), float(est_xy[1]), est_z], dtype=float)

        T_world_cam = TransformSE3(
            parent_frame="world",
            child_frame="camera",
            matrix=frame.extrinsics.T_world_camera,
        )
        T_world_marker = TransformSE3.from_xyz_rot(
            parent_frame="world",
            child_frame="reference_marker",
            xyz_m=est_xyz,
            rot=yaw_to_rotation_matrix(yaw_rad),
        )
        T_camera_marker = T_world_cam.inverse() @ T_world_marker
        return MarkerPoseEstimate(
            found=True,
            position_world_m=est_xyz,
            yaw_rad=yaw_rad,
            T_camera_marker=T_camera_marker,
            pixel_count=int(plate_pts.shape[0]),
            fit=fit,
            reason=(
                "RGB-D reference marker localised (SE2 refined)"
                if self.refine_marker_se2
                else "RGB-D reference marker localised"
            ),
        )

    @staticmethod
    def _soft_box_indicator(
        lx: np.ndarray,
        ly: np.ndarray,
        cx: float,
        cy: float,
        hx: float,
        hy: float,
        smooth_m: float,
    ) -> np.ndarray:
        """Differentiable 2D axis-aligned box indicator on the marker plane."""
        sx = 1.0 / (1.0 + np.exp(np.clip((np.abs(lx - cx) - hx) / smooth_m, -40.0, 40.0)))
        sy = 1.0 / (1.0 + np.exp(np.clip((np.abs(ly - cy) - hy) / smooth_m, -40.0, 40.0)))
        return sx * sy

    def _project_roi_plane(
        self,
        frame: RGBDFrame,
        init_xy: np.ndarray,
        half_extent_m: float,
        surface_z_m: float,
    ) -> tuple[int, int, int, int, np.ndarray, float] | None:
        """Back-project camera rays for an ROI crop onto the horizontal plane ``z = surface_z_m``."""
        h_img, w_img = frame.rgb.shape[:2]
        intr = frame.intrinsics
        t_c_w = np.linalg.inv(frame.extrinsics.T_world_camera)
        pts_w = np.array(
            [
                [float(init_xy[0]) + dx, float(init_xy[1]) + dy, surface_z_m, 1.0]
                for dx in (-half_extent_m, half_extent_m)
                for dy in (-half_extent_m, half_extent_m)
            ],
            dtype=float,
        )
        pts_c = (t_c_w @ pts_w.T)[:3]
        if np.any(np.abs(pts_c[2]) < 1e-6):
            return None
        us_p = intr.fx * (pts_c[0] / pts_c[2]) + intr.cx
        vs_p = intr.fy * (pts_c[1] / pts_c[2]) + intr.cy
        u0 = max(0, int(np.floor(us_p.min())) - 3)
        u1 = min(w_img, int(np.ceil(us_p.max())) + 4)
        v0 = max(0, int(np.floor(vs_p.min())) - 3)
        v1 = min(h_img, int(np.ceil(vs_p.max())) + 4)
        if (u1 - u0) < 10 or (v1 - v0) < 10:
            return None

        uu, vv = np.meshgrid(np.arange(u0, u1, dtype=float), np.arange(v0, v1, dtype=float))
        uv = np.column_stack((uu.ravel(), vv.ravel()))
        d_unit = np.ones(uv.shape[0], dtype=float)
        p1, ok1 = backproject_to_world(uv, d_unit, intr, frame.extrinsics)
        p2, ok2 = backproject_to_world(uv, 2.0 * d_unit, intr, frame.extrinsics)
        if not (np.all(ok1) and np.all(ok2)):
            return None
        cam_o = 2.0 * p1 - p2
        ray_dir = p2 - p1
        if np.any(np.abs(ray_dir[:, 2]) < 1e-6):
            return None
        t_hit = (surface_z_m - cam_o[:, 2]) / ray_dir[:, 2]
        px_xy = (cam_o + t_hit[:, None] * ray_dir)[:, :2]
        px_scale = abs(float(px_xy[1, 0] - px_xy[0, 0])) + abs(float(px_xy[1, 1] - px_xy[0, 1]))
        smooth_m = max(0.0008, 0.55 * px_scale)
        return u0, u1, v0, v1, px_xy, smooth_m

    @staticmethod
    def _unrefined_fit(init_xy: np.ndarray, init_yaw: float) -> Se2Fit:
        """Fit placeholder when no refinement was possible: infinite covariance, not accepted."""
        return Se2Fit(
            np.asarray(init_xy, dtype=float).copy(), float(init_yaw),
            np.diag([np.inf, np.inf, np.inf]), float("inf"), float("inf"), 0, False,
        )

    @staticmethod
    def _se2_covariance(residual_fn, x: np.ndarray) -> tuple[np.ndarray, float, float, int]:
        """Return ``(cov, sigma_r, rms, m)`` with ``cov = sigma_r^2 (J^T J)^-1`` at ``x`` (undamped)."""
        r = residual_fn(x)
        m = int(r.size)
        eps = np.array([1e-5, 1e-5, 1e-4], dtype=float)
        jac = np.empty((m, 3), dtype=float)
        for j in range(3):
            xp = x.copy()
            xp[j] += eps[j]
            jac[:, j] = (residual_fn(xp) - r) / eps[j]
        rr = float(np.dot(r, r))
        sigma_r = math.sqrt(rr / max(m - 3, 1))
        try:
            cov = sigma_r**2 * np.linalg.inv(jac.T @ jac)
            cov = 0.5 * (cov + cov.T)
        except np.linalg.LinAlgError:
            cov = np.diag([np.inf, np.inf, np.inf])
        return cov, sigma_r, math.sqrt(rr / max(m, 1)), m

    @classmethod
    def _solve_se2_gauss_newton(cls, residual_fn, init_xy: np.ndarray, init_yaw: float) -> Se2Fit:
        """Damped Gauss-Newton SE(2) fit (+/-15 mm, +/-15 deg bound) returning pose and covariance."""
        xy, yaw, accepted = cls._gauss_newton(residual_fn, init_xy, init_yaw)
        cov, sigma_r, rms, m = cls._se2_covariance(residual_fn, np.array([xy[0], xy[1], yaw], dtype=float))
        return Se2Fit(np.asarray(xy, dtype=float).copy(), float(yaw), cov, sigma_r, rms, m, accepted)

    @staticmethod
    def _gauss_newton(
        residual_fn,
        init_xy: np.ndarray,
        init_yaw: float,
    ) -> tuple[np.ndarray, float, bool]:
        """Run damped Gauss-Newton SE(2) optimisation bounded within +/-15 mm and +/-15 deg."""
        x = np.array([float(init_xy[0]), float(init_xy[1]), float(init_yaw)], dtype=float)
        eps = np.array([1e-5, 1e-5, 1e-4], dtype=float)
        damp = np.diag([1e-4, 1e-4, 1e-7])
        for _ in range(15):
            r0 = residual_fn(x)
            cost0 = 0.5 * float(np.dot(r0, r0))
            jac = np.empty((r0.size, 3), dtype=float)
            for j in range(3):
                xp = x.copy()
                xp[j] += eps[j]
                jac[:, j] = (residual_fn(xp) - r0) / eps[j]
            try:
                step = -np.linalg.solve(jac.T @ jac + damp, jac.T @ r0)
            except np.linalg.LinAlgError:
                break
            xy_step = float(np.linalg.norm(step[:2]))
            if xy_step > 0.01:
                step *= 0.01 / xy_step
            if abs(float(step[2])) > 0.2:
                step *= 0.2 / abs(float(step[2]))
            accepted = False
            for alpha in (1.0, 0.5, 0.25):
                x_cand = x + alpha * step
                r_cand = residual_fn(x_cand)
                if 0.5 * float(np.dot(r_cand, r_cand)) < cost0:
                    x = x_cand
                    accepted = True
                    break
            if not accepted:
                break
            if float(np.linalg.norm(step[:2])) < 1e-7 and abs(float(step[2])) < 1e-6:
                break

        dyaw = ((float(x[2]) - float(init_yaw) + math.pi) % (2.0 * math.pi)) - math.pi
        if float(np.linalg.norm(x[:2] - init_xy)) > 0.015 or abs(math.degrees(dyaw)) > 15.0:
            return init_xy, init_yaw, False
        return x[:2].copy(), ((float(x[2]) + math.pi) % (2.0 * math.pi)) - math.pi, True

    def _refine_bracket_pose_se2(
        self,
        frame: RGBDFrame,
        init_xy: np.ndarray,
        init_yaw: float,
        surface_z_m: float,
    ) -> Se2Fit:
        """Refine planar bracket ``(x, y, yaw)`` via top-surface CAD template alignment."""
        proj = self._project_roi_plane(frame, init_xy, half_extent_m=0.044, surface_z_m=surface_z_m)
        if proj is None:
            return self._unrefined_fit(init_xy, init_yaw)
        u0, u1, v0, v1, px_xy, smooth_m = proj

        crop_rgb = frame.rgb[v0:v1, u0:u1].reshape(-1, 3).astype(float) / 255.0
        r_c, g_c, b_c = crop_rgb[:, 0], crop_rgb[:, 1], crop_rgb[:, 2]
        copper_ex = np.clip(r_c - 0.5 * (g_c + b_c), 0.0, 1.0)
        blue_ex = np.clip(b_c - 0.5 * (r_c + g_c), 0.0, 1.0)

        # Exclude lower side-wall perspective pixels using depth-filtered mask weights.
        uu, vv = np.meshgrid(np.arange(u0, u1, dtype=float), np.arange(v0, v1, dtype=float))
        uv = np.column_stack((uu.ravel(), vv.ravel()))
        depths_roi = frame.depth_m[v0:v1, u0:u1].ravel()
        valid_roi = frame.valid_mask[v0:v1, u0:u1].ravel() & np.isfinite(depths_roi)
        pts_roi, _ = backproject_to_world(uv, np.where(valid_roi, depths_roi, 1.0), frame.intrinsics, frame.extrinsics)
        is_side_wall = (
            valid_roi
            & (copper_ex > 0.08)
            & (pts_roi[:, 2] < surface_z_m - 0.005)
            & (pts_roi[:, 2] > self.table_surface_z_m + 0.006)
        )
        weight = np.where(is_side_wall, 0.0, 1.0)
        c_max = max(0.15, float(np.percentile(copper_ex, 96)))
        b_max = max(0.12, float(np.percentile(blue_ex, 99)))

        def _residuals(params: np.ndarray) -> np.ndarray:
            cx, cy, yaw = float(params[0]), float(params[1]), float(params[2])
            dx_v = px_xy[:, 0] - cx
            dy_v = px_xy[:, 1] - cy
            c_y, s_y = math.cos(yaw), math.sin(yaw)
            lx = c_y * dx_v + s_y * dy_v
            ly = -s_y * dx_v + c_y * dy_v
            m_body = self._soft_box_indicator(lx, ly, 0.0, 0.0, 0.022, 0.018, smooth_m)
            m_key = self._soft_box_indicator(lx, ly, 0.024, 0.0, 0.006, 0.008, smooth_m)
            m_copper = np.maximum(m_body, m_key)
            dist_datum = np.hypot(lx - 0.023, ly)
            m_datum = 1.0 / (1.0 + np.exp(np.clip((dist_datum - 0.0045) / smooth_m, -40.0, 40.0)))
            pred_c = np.clip(m_copper * (1.0 - m_datum), 0.0, 1.0) * c_max
            pred_b = m_datum * b_max
            return np.concatenate((weight * (pred_c - copper_ex), weight * 2.0 * (pred_b - blue_ex)))

        return self._solve_se2_gauss_newton(_residuals, init_xy, init_yaw)

    def _refine_marker_pose_se2(
        self,
        frame: RGBDFrame,
        init_xy: np.ndarray,
        init_yaw: float,
        surface_z_m: float,
    ) -> Se2Fit:
        """Refine planar marker ``(x, y, yaw)`` via continuous subpixel template fit."""
        proj = self._project_roi_plane(frame, init_xy, half_extent_m=0.045, surface_z_m=surface_z_m)
        if proj is None:
            return self._unrefined_fit(init_xy, init_yaw)
        u0, u1, v0, v1, px_xy, smooth_m = proj

        crop_rgb = frame.rgb[v0:v1, u0:u1].reshape(-1, 3).astype(float) / 255.0
        lum = np.mean(crop_rgb, axis=1)
        g_ex = crop_rgb[:, 1] - 0.5 * (crop_rgb[:, 0] + crop_rgb[:, 2])

        white_v = float(np.percentile(lum, 92))
        black_v = float(np.percentile(lum, 5))
        crop_l2d = lum.reshape(v1 - v0, u1 - u0)
        border_vals = np.concatenate((crop_l2d[0, :], crop_l2d[-1, :], crop_l2d[:, 0], crop_l2d[:, -1]))
        tbl_v = float(np.median(border_vals))
        g_max = max(0.15, float(np.percentile(g_ex, 98)))

        def _residuals(params: np.ndarray) -> np.ndarray:
            cx, cy, yaw = float(params[0]), float(params[1]), float(params[2])
            dx_v = px_xy[:, 0] - cx
            dy_v = px_xy[:, 1] - cy
            c_y, s_y = math.cos(yaw), math.sin(yaw)
            lx = c_y * dx_v + s_y * dy_v
            ly = -s_y * dx_v + c_y * dy_v
            m_plate = self._soft_box_indicator(lx, ly, 0.0, 0.0, 0.030, 0.030, smooth_m)
            m_bn = self._soft_box_indicator(lx, ly, 0.026, 0.0, 0.004, 0.030, smooth_m)
            m_bs = self._soft_box_indicator(lx, ly, -0.026, 0.0, 0.004, 0.030, smooth_m)
            m_dir = self._soft_box_indicator(lx, ly, 0.014, 0.0, 0.007, 0.012, smooth_m)
            m_cor = self._soft_box_indicator(lx, ly, -0.012, 0.012, 0.007, 0.007, smooth_m)
            m_green = np.clip(m_dir + m_cor, 0.0, 1.0)
            m_dark = np.clip(m_bn + m_bs, 0.0, 1.0)
            pred_lum = (1.0 - m_plate) * tbl_v + m_plate * (
                (1.0 - m_dark) * ((1.0 - m_green) * white_v + m_green * (0.48 * white_v))
                + m_dark * black_v
            )
            pred_g = m_green * g_max
            return np.concatenate((pred_lum - lum, 2.0 * (pred_g - g_ex)))

        return self._solve_se2_gauss_newton(_residuals, init_xy, init_yaw)
