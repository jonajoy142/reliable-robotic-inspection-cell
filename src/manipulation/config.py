"""Configuration loading and MuJoCo model initialisation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


DEFAULT_CONFIG_PATH = get_project_root() / "config" / "simulation.yaml"


@dataclass(frozen=True)
class ModelConfig:
    """MuJoCo model path and entity names."""

    path: Path
    end_effector_site: str
    joints: tuple[str, ...]
    actuators: tuple[str, ...]


@dataclass(frozen=True)
class RuntimeSimulationConfig:
    """Default runtime simulation parameters."""

    realtime_sync: bool
    initial_angles_deg: tuple[float, ...]


@dataclass(frozen=True)
class ControllerConfig:
    """Joint-space position controller parameters."""

    default_step_duration_s: float
    position_tolerance_rad: float
    velocity_tolerance_rad_s: float
    max_settle_steps: int
    integral_trim_gain_s_inv: float = 0.0
    max_integral_trim_rad: float = 0.03
    cartesian_tolerance_m: float | None = None


@dataclass(frozen=True)
class IKConfig:
    """Damped Least Squares inverse kinematics parameters."""

    damping: float
    tolerance_m: float
    max_iterations: int
    max_step_rad: float
    orientation_tolerance_deg: float = 0.50


@dataclass(frozen=True)
class GripperConfig:
    """Parallel-jaw gripper dimensions, limits, and actuator parameters."""

    joints: tuple[str, str]
    finger_pad_geoms: tuple[str, str]
    actuator: str
    tendon: str
    min_width_m: float
    max_width_m: float
    open_width_m: float
    close_width_m: float
    width_tolerance_m: float
    velocity_tolerance_m_s: float
    default_move_duration_s: float
    max_settle_steps: int
    finger_length_m: float
    finger_thickness_m: float
    finger_height_m: float


@dataclass(frozen=True)
class ObjectSpec:
    """Metadata for a dynamic test object on the inspection table."""

    name: str
    body_name: str
    geom_name: str
    joint_name: str
    grasp_z_offset_m: float
    half_height_m: float
    width_m: float


@dataclass(frozen=True)
class PickPlaceConfig:
    """Configurable pick-and-place trajectory and verification tolerances."""

    support_geom: str
    table_surface_z_m: float
    approach_height_m: float
    lift_height_m: float
    place_clearance_m: float
    move_duration_s: float
    grasp_settle_steps: int
    release_settle_steps: int
    min_lift_gain_m: float
    max_grasp_distance_m: float
    min_grasped_width_m: float
    placement_xy_tolerance_m: float
    placement_z_tolerance_m: float
    settled_speed_tolerance_m_s: float
    default_target_object: str
    default_destination_x_m: float
    default_destination_y_m: float


@dataclass(frozen=True)
class WorkspaceBounds:
    """Axis-aligned task workspace bounds in world coordinates (metres)."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def contains(self, position: Any) -> bool:
        """Return True if an XYZ coordinate lies within the workspace bounds."""
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        return (
            self.x_min <= x <= self.x_max
            and self.y_min <= y <= self.y_max
            and self.z_min <= z <= self.z_max
        )


@dataclass(frozen=True)
class WorkspaceConfig:
    """Workspace sampling configuration."""

    task_bounds: WorkspaceBounds
    sample_step_deg: float
    output_csv: Path


@dataclass(frozen=True)
class CollisionConfig:
    """Collision classification configuration."""

    contact_distance_threshold_m: float
    robot_geoms: frozenset[str]
    table_geoms: frozenset[str]
    excluded_pairs: tuple[str, ...]


@dataclass(frozen=True)
class SimulationConfig:
    """Top-level configuration loaded from ``config/simulation.yaml``."""

    model: ModelConfig
    simulation: RuntimeSimulationConfig
    controller: ControllerConfig
    ik: IKConfig
    gripper: GripperConfig
    objects: dict[str, ObjectSpec]
    pick_and_place: PickPlaceConfig
    workspace: WorkspaceConfig
    collision: CollisionConfig


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar string into bool, int, float, or str."""
    value = raw.strip()
    if not value:
        return ""
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        return [_parse_scalar(item) for item in inner.split(",")] if inner else []
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _strip_inline_comment(line: str) -> str:
    """Remove trailing YAML comments outside single/double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML parser for environments without PyYAML."""
    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_inline_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.strip()))

    def parse_block(index: int, expected_indent: int) -> tuple[Any, int]:
        if index >= len(tokens):
            return {}, index
        if tokens[index][1].startswith("- "):
            items: list[Any] = []
            while index < len(tokens):
                indent, content = tokens[index]
                if indent < expected_indent or not content.startswith("- "):
                    break
                items.append(_parse_scalar(content[2:]))
                index += 1
            return items, index

        mapping: dict[str, Any] = {}
        while index < len(tokens):
            indent, content = tokens[index]
            if indent < expected_indent or content.startswith("- "):
                break
            if ":" not in content:
                raise ValueError(f"Invalid YAML line: {content!r}")
            key, rest = content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            index += 1
            if rest:
                mapping[key] = _parse_scalar(rest)
            elif index < len(tokens) and tokens[index][0] > indent:
                child_indent = tokens[index][0]
                child, index = parse_block(index, child_indent)
                mapping[key] = child
            else:
                mapping[key] = {}
        return mapping, index

    parsed, _ = parse_block(0, 0)
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML configuration must be a mapping")
    return parsed


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary, using PyYAML when installed."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
    except ModuleNotFoundError:
        data = _parse_simple_yaml(text)

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in configuration file {path}")
    return data


def _resolve_repo_path(raw_path: str | Path, project_root: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (project_root / path).resolve()


def load_simulation_config(config_path: Path | str | None = None) -> SimulationConfig:
    """Load and validate the simulation configuration YAML file."""
    project_root = get_project_root()
    resolved_path = (
        Path(config_path).resolve()
        if config_path is not None
        else DEFAULT_CONFIG_PATH
    )
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    raw = load_yaml_mapping(resolved_path)
    model_raw = raw["model"]
    sim_raw = raw["simulation"]
    ctrl_raw = raw["controller"]
    ik_raw = raw["ik"]
    grip_raw = raw["gripper"]
    objs_raw = raw["objects"]
    pp_raw = raw["pick_and_place"]
    ws_raw = raw["workspace"]
    bounds_raw = ws_raw["task_bounds"]
    col_raw = raw["collision"]

    objects: dict[str, ObjectSpec] = {}
    for name, spec_raw in objs_raw.items():
        objects[str(name)] = ObjectSpec(
            name=str(name),
            body_name=str(spec_raw["body_name"]),
            geom_name=str(spec_raw["geom_name"]),
            joint_name=str(spec_raw["joint_name"]),
            grasp_z_offset_m=float(spec_raw["grasp_z_offset_m"]),
            half_height_m=float(spec_raw["half_height_m"]),
            width_m=float(spec_raw["width_m"]),
        )

    grip_joints = tuple(str(j) for j in grip_raw["joints"])
    grip_pads = tuple(str(g) for g in grip_raw["finger_pad_geoms"])
    if len(grip_joints) != 2 or len(grip_pads) != 2:
        raise ValueError("Gripper configuration requires exactly two joints and two finger pads")

    return SimulationConfig(
        model=ModelConfig(
            path=_resolve_repo_path(model_raw["path"], project_root),
            end_effector_site=str(model_raw["end_effector_site"]),
            joints=tuple(str(j) for j in model_raw["joints"]),
            actuators=tuple(str(a) for a in model_raw["actuators"]),
        ),
        simulation=RuntimeSimulationConfig(
            realtime_sync=bool(sim_raw["realtime_sync"]),
            initial_angles_deg=tuple(float(v) for v in sim_raw["initial_angles_deg"]),
        ),
        controller=ControllerConfig(
            default_step_duration_s=float(ctrl_raw["default_step_duration_s"]),
            position_tolerance_rad=float(ctrl_raw["position_tolerance_rad"]),
            velocity_tolerance_rad_s=float(ctrl_raw["velocity_tolerance_rad_s"]),
            max_settle_steps=int(ctrl_raw["max_settle_steps"]),
        ),
        ik=IKConfig(
            damping=float(ik_raw["damping"]),
            tolerance_m=float(ik_raw["tolerance_m"]),
            max_iterations=int(ik_raw["max_iterations"]),
            max_step_rad=float(ik_raw["max_step_rad"]),
            orientation_tolerance_deg=float(ik_raw.get("orientation_tolerance_deg", 0.50)),
        ),
        gripper=GripperConfig(
            joints=(grip_joints[0], grip_joints[1]),
            finger_pad_geoms=(grip_pads[0], grip_pads[1]),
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
        ),
        objects=objects,
        pick_and_place=PickPlaceConfig(
            support_geom=str(pp_raw["support_geom"]),
            table_surface_z_m=float(pp_raw["table_surface_z_m"]),
            approach_height_m=float(pp_raw["approach_height_m"]),
            lift_height_m=float(pp_raw["lift_height_m"]),
            place_clearance_m=float(pp_raw["place_clearance_m"]),
            move_duration_s=float(pp_raw["move_duration_s"]),
            grasp_settle_steps=int(pp_raw["grasp_settle_steps"]),
            release_settle_steps=int(pp_raw["release_settle_steps"]),
            min_lift_gain_m=float(pp_raw["min_lift_gain_m"]),
            max_grasp_distance_m=float(pp_raw["max_grasp_distance_m"]),
            min_grasped_width_m=float(pp_raw["min_grasped_width_m"]),
            placement_xy_tolerance_m=float(pp_raw["placement_xy_tolerance_m"]),
            placement_z_tolerance_m=float(pp_raw["placement_z_tolerance_m"]),
            settled_speed_tolerance_m_s=float(pp_raw["settled_speed_tolerance_m_s"]),
            default_target_object=str(pp_raw["default_target_object"]),
            default_destination_x_m=float(pp_raw["default_destination_x_m"]),
            default_destination_y_m=float(pp_raw["default_destination_y_m"]),
        ),
        workspace=WorkspaceConfig(
            task_bounds=WorkspaceBounds(
                x_min=float(bounds_raw["x_min"]),
                x_max=float(bounds_raw["x_max"]),
                y_min=float(bounds_raw["y_min"]),
                y_max=float(bounds_raw["y_max"]),
                z_min=float(bounds_raw["z_min"]),
                z_max=float(bounds_raw["z_max"]),
            ),
            sample_step_deg=float(ws_raw["sample_step_deg"]),
            output_csv=_resolve_repo_path(ws_raw["output_csv"], project_root),
        ),
        collision=CollisionConfig(
            contact_distance_threshold_m=float(col_raw["contact_distance_threshold_m"]),
            robot_geoms=frozenset(str(g) for g in col_raw["robot_geoms"]),
            table_geoms=frozenset(str(g) for g in col_raw["table_geoms"]),
            excluded_pairs=tuple(str(p) for p in col_raw.get("excluded_pairs", ())),
        ),
    )


def load_model(
    model_path: Path | str | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a MuJoCo XML model and allocate its runtime ``MjData`` state."""
    if model_path is None:
        resolved = load_simulation_config().model.path
    else:
        resolved = Path(model_path).resolve()

    if not resolved.is_file():
        raise FileNotFoundError(f"MuJoCo XML model not found: {resolved}")

    model = mujoco.MjModel.from_xml_path(str(resolved))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data
