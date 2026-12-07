"""Manipulation package for kinematics, control, gripper, collision checking, and pick-and-place."""

from manipulation.collision_checker import CollisionChecker, CollisionReport, ContactPair
from manipulation.config import (
    CollisionConfig,
    ControllerConfig,
    GripperConfig,
    IKConfig,
    ModelConfig,
    ObjectSpec,
    PickPlaceConfig,
    SimulationConfig,
    WorkspaceBounds,
    WorkspaceConfig,
    get_project_root,
    load_model,
    load_simulation_config,
)
from manipulation.controller import JointLimitError, MoveResult, RobotController
from manipulation.fault_injection import FaultConfig, FaultInjector, FaultType
from manipulation.fixture_verification import (
    FixturePlacementMetrics,
    FixturePlacementVerifier,
)
from manipulation.gripper import GripperController, GripperLimitError, GripperStatus
from manipulation.kinematics import (
    ForwardKinematics,
    IKResult,
    InverseKinematicsSolver,
    JointLimits,
    PoseIKResult,
    PoseInverseKinematicsSolver,
    desired_tilted_gripper_rotation,
    desired_vertical_gripper_rotation,
    rotation_error_vector,
)
from manipulation.objects import ObjectContactSummary, ObjectManager, ObjectPose
from manipulation.pick_and_place import PickAndPlaceExecutor, PickPlaceResult
from manipulation.verification import (
    GraspState,
    GraspVerificationResult,
    GraspVerifier,
    PlacementOutcome,
    PlacementVerificationResult,
    PlacementVerifier,
)
from manipulation.workspace import WorkspaceAnalyzer, WorkspaceSample, WorkspaceSummary

__all__ = [
    "CollisionChecker",
    "CollisionConfig",
    "CollisionReport",
    "ContactPair",
    "ControllerConfig",
    "FaultConfig",
    "FaultInjector",
    "FaultType",
    "FixturePlacementMetrics",
    "FixturePlacementVerifier",
    "ForwardKinematics",
    "GraspState",
    "GraspVerificationResult",
    "GraspVerifier",
    "GripperConfig",
    "GripperController",
    "GripperLimitError",
    "GripperStatus",
    "IKConfig",
    "IKResult",
    "InverseKinematicsSolver",
    "JointLimitError",
    "JointLimits",
    "ModelConfig",
    "MoveResult",
    "ObjectContactSummary",
    "ObjectManager",
    "ObjectPose",
    "ObjectSpec",
    "PickAndPlaceExecutor",
    "PickPlaceConfig",
    "PickPlaceResult",
    "PlacementOutcome",
    "PlacementVerificationResult",
    "PlacementVerifier",
    "PoseIKResult",
    "PoseInverseKinematicsSolver",
    "RobotController",
    "SimulationConfig",
    "WorkspaceAnalyzer",
    "WorkspaceBounds",
    "WorkspaceConfig",
    "WorkspaceSample",
    "WorkspaceSummary",
    "desired_tilted_gripper_rotation",
    "desired_vertical_gripper_rotation",
    "get_project_root",
    "load_model",
    "load_simulation_config",
    "rotation_error_vector",
]
