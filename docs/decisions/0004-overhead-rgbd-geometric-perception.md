# ADR 0004: Overhead RGB-D Camera and Non-AI Geometric Localisation

- **Status:** Accepted
- **Date:** 2026-12-01
- **Decision owners:** Project maintainer

## Context

Milestone 6 introduces camera perception so the 3-DOF + gripper inspection cell estimates target object 3D positions from simulated sensor observations instead of simulator state queries (`ObjectManager.get_pose()`), while keeping perception non-AI, modular, and strictly separated from ground-truth scoring.

## Decision

1. **Fixed Overhead Pinhole Camera (`overhead_rgbd_camera`):** Place a world-fixed RGB-D camera at `(0.55, 0.0, 1.45)` m with `quat="1 0 0 0"` and `fovy="52"` in `simulation/models/inspection_cell.xml` (alongside `<global offwidth="1280" offheight="720"/>`), centered directly above `table_top` (`Z = 0.35` m, working distance `1.10` m). Clear line-of-sight is established before observation by commanding the arm to `observe_arm_angles_deg: [90.0, -45.0, 60.0]`.
2. **OpenGL-to-OpenCV Optical Frame Alignment (`src/perception/transforms.py`):** Convert MuJoCo's OpenGL camera rotation matrix `data.cam_xmat` (`+X` right, `+Y` up, `-Z` forward) to OpenCV optical coordinates (`+X` right, `+Y` down, `+Z` forward) via `R_world_opt = R_mj @ diag(1, -1, -1)` so standard pinhole back-projection `(u - cx) * z / fx, (v - cy) * z / fy, z` composes directly with `T_world_camera`.
3. **Top-Face Geometric Centroid Estimation (`src/perception/localisation.py`):** Because an overhead perspective sensor observes an object's top surface and partial inner side walls, naive full-mask medians underestimate grasp Z (biasing upward toward the top face). `GeometricLocaliser` extracts pixels matching the target MuJoCo geom ID, filters pixels within `6 mm` of the 95th-percentile world Z (top face), and computes `z_center = 0.5 * (z_top + table_surface_z_m)` strictly from vision measurements and configured table geometry. Ground truth may be supplied only for error telemetry.
4. **Explicit Perception Failure States (`LocalisationStatus`):** Classify `OUT_OF_VIEW` (0 mask pixels), `INVALID_DEPTH` (non-finite or clipped depth), `OCCLUDED_OR_PARTIAL` (`< min_object_pixels = 25`), and `DEPTH_DISCONTINUITY` (percentile depth spread `> 0.15` m) rather than passing noisy coordinates to IK.

## Consequences

- Across all three table objects (`part_block`, `part_cylinder`, `part_small_block`), measured camera-only 3D localisation error is `0.6 mm` to `1.6 mm`, enabling end-to-end physical pick-and-place (`PLACEMENT_SUCCESS`, `xy_err = 0.0033 m`) without reading simulator object coordinates.
- Offscreen `mujoco.Renderer` creation requires an active desktop OpenGL/CGL context on macOS (outside sandboxed headless shells), and MuJoCo logs `ARB_clip_control unavailable while mjDEPTH_ZEROFAR requested`; short-range (`1.10 m`) metric accuracy remains sub-millimetre.
- Wrist-mounted cameras and learned/VLM perception in later milestones can plug directly into `RGBDFrame` and `LocalisationResult` contracts without rewriting kinematics or manipulation control.
