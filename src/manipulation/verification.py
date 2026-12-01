"""Independent grasp and placement verification using physical simulation evidence.

These verifiers intentionally do not inspect gripper or controller command flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

import numpy as np

from manipulation.config import PickPlaceConfig
from manipulation.gripper import GripperController
from manipulation.kinematics import ForwardKinematics
from manipulation.objects import ObjectManager


class GraspState(str, Enum):
    """Distinguished physical states during and after a grasp attempt."""

    GRIPPER_CLOSED_EMPTY = "GRIPPER_CLOSED_EMPTY"
    OBJECT_CONTACTED = "OBJECT_CONTACTED"
    OBJECT_GRASPED = "OBJECT_GRASPED"
    OBJECT_DROPPED = "OBJECT_DROPPED"


@dataclass(frozen=True)
class GraspVerificationResult:
    """Independent physical assessment of whether an object is grasped."""

    state: GraspState
    is_grasped: bool
    object_height_m: float
    height_gain_m: float
    ee_to_object_distance_m: float
    left_finger_contact: bool
    right_finger_contact: bool
    opening_width_m: float
    reason: str


class PlacementOutcome(str, Enum):
    """Independent placement outcome classifications."""

    PLACEMENT_SUCCESS = "PLACEMENT_SUCCESS"
    PLACEMENT_FAILED = "PLACEMENT_FAILED"
    PLACEMENT_UNCERTAIN = "PLACEMENT_UNCERTAIN"


@dataclass(frozen=True)
class PlacementVerificationResult:
    """Independent physical assessment of post-release object placement."""

    outcome: PlacementOutcome
    xy_error_m: float
    z_error_m: float
    speed_m_s: float
    resting_on_support: bool
    carried_by_gripper: bool
    reason: str


class GraspVerifier:
    """Verifies physical object grasp from height, contacts, proximity, and jaw width."""

    def __init__(
        self,
        kinematics: ForwardKinematics,
        gripper: GripperController,
        objects: ObjectManager,
        config: PickPlaceConfig,
    ) -> None:
        self.kinematics = kinematics
        self.gripper = gripper
        self.objects = objects
        self.config = config

    def verify(
        self,
        object_name: str,
        initial_object_z_m: float,
        expect_lifted: bool = True,
        previously_grasped: bool = False,
    ) -> GraspVerificationResult:
        """Assess physical grasp state without consulting gripper command flags."""
        pose = self.objects.get_pose(object_name)
        contacts = self.objects.get_contacts(object_name)
        ee_pos = self.kinematics.compute_ee_position(self.objects.data)
        ee_dist = float(np.linalg.norm(pose.position_m - ee_pos))
        height_gain = float(pose.position_m[2] - initial_object_z_m)
        width = self.gripper.get_opening_width_m()

        opposing_contacts = (
            contacts.left_finger_contact and contacts.right_finger_contact
        )
        any_finger_contact = (
            contacts.left_finger_contact or contacts.right_finger_contact
        )
        width_consistent = width >= self.config.min_grasped_width_m
        close_to_ee = ee_dist <= self.config.max_grasp_distance_m
        lifted_clear = (
            height_gain >= self.config.min_lift_gain_m
            and not contacts.support_contact
        )

        if opposing_contacts and close_to_ee and width_consistent and (
            lifted_clear or not expect_lifted
        ):
            return GraspVerificationResult(
                state=GraspState.OBJECT_GRASPED,
                is_grasped=True,
                object_height_m=float(pose.position_m[2]),
                height_gain_m=height_gain,
                ee_to_object_distance_m=ee_dist,
                left_finger_contact=contacts.left_finger_contact,
                right_finger_contact=contacts.right_finger_contact,
                opening_width_m=width,
                reason=(
                    f"Opposing finger contacts active, object width={width:.4f} m, "
                    f"dist_to_tip={ee_dist:.4f} m, lift_gain={height_gain:.4f} m"
                ),
            )

        if previously_grasped:
            return GraspVerificationResult(
                state=GraspState.OBJECT_DROPPED,
                is_grasped=False,
                object_height_m=float(pose.position_m[2]),
                height_gain_m=height_gain,
                ee_to_object_distance_m=ee_dist,
                left_finger_contact=contacts.left_finger_contact,
                right_finger_contact=contacts.right_finger_contact,
                opening_width_m=width,
                reason=(
                    f"Object dropped or lost grasp stability "
                    f"(lift_gain={height_gain:.4f} m, dist={ee_dist:.4f} m, "
                    f"contacts=L:{contacts.left_finger_contact}/R:{contacts.right_finger_contact})"
                ),
            )

        if any_finger_contact:
            return GraspVerificationResult(
                state=GraspState.OBJECT_CONTACTED,
                is_grasped=False,
                object_height_m=float(pose.position_m[2]),
                height_gain_m=height_gain,
                ee_to_object_distance_m=ee_dist,
                left_finger_contact=contacts.left_finger_contact,
                right_finger_contact=contacts.right_finger_contact,
                opening_width_m=width,
                reason=(
                    f"Finger contact detected without sustained lifted grasp "
                    f"(L={contacts.left_finger_contact}, R={contacts.right_finger_contact}, "
                    f"lift_gain={height_gain:.4f} m, support_contact={contacts.support_contact})"
                ),
            )

        return GraspVerificationResult(
            state=GraspState.GRIPPER_CLOSED_EMPTY,
            is_grasped=False,
            object_height_m=float(pose.position_m[2]),
            height_gain_m=height_gain,
            ee_to_object_distance_m=ee_dist,
            left_finger_contact=False,
            right_finger_contact=False,
            opening_width_m=width,
            reason=(
                f"No finger contact with '{object_name}' "
                f"(opening_width={width:.4f} m, dist_to_tip={ee_dist:.4f} m)"
            ),
        )


class PlacementVerifier:
    """Verifies post-release object placement independently of release commands."""

    def __init__(
        self,
        objects: ObjectManager,
        config: PickPlaceConfig,
    ) -> None:
        self.objects = objects
        self.config = config

    def verify(
        self,
        object_name: str,
        destination_xy: Sequence[float],
    ) -> PlacementVerificationResult:
        """Verify destination XY, support contact, release separation, and settling."""
        spec = self.objects.get_spec(object_name)
        pose = self.objects.get_pose(object_name)
        contacts = self.objects.get_contacts(object_name)

        dest_x, dest_y = float(destination_xy[0]), float(destination_xy[1])
        xy_error = math.hypot(float(pose.position_m[0]) - dest_x, float(pose.position_m[1]) - dest_y)
        expected_z = self.config.table_surface_z_m + spec.half_height_m
        z_error = abs(float(pose.position_m[2]) - expected_z)
        carried = contacts.left_finger_contact or contacts.right_finger_contact
        resting = contacts.support_contact and z_error <= self.config.placement_z_tolerance_m
        settled = pose.speed_m_s <= self.config.settled_speed_tolerance_m_s

        if carried:
            return PlacementVerificationResult(
                outcome=PlacementOutcome.PLACEMENT_FAILED,
                xy_error_m=xy_error,
                z_error_m=z_error,
                speed_m_s=pose.speed_m_s,
                resting_on_support=resting,
                carried_by_gripper=True,
                reason=f"Object '{object_name}' is still in contact with gripper fingers",
            )

        if not settled:
            return PlacementVerificationResult(
                outcome=PlacementOutcome.PLACEMENT_UNCERTAIN,
                xy_error_m=xy_error,
                z_error_m=z_error,
                speed_m_s=pose.speed_m_s,
                resting_on_support=resting,
                carried_by_gripper=False,
                reason=(
                    f"Object '{object_name}' is still moving "
                    f"(speed={pose.speed_m_s:.4f} m/s > {self.config.settled_speed_tolerance_m_s:.4f})"
                ),
            )

        if not resting:
            return PlacementVerificationResult(
                outcome=PlacementOutcome.PLACEMENT_FAILED,
                xy_error_m=xy_error,
                z_error_m=z_error,
                speed_m_s=pose.speed_m_s,
                resting_on_support=False,
                carried_by_gripper=False,
                reason=(
                    f"Object '{object_name}' is not resting on support surface "
                    f"(support_contact={contacts.support_contact}, z_err={z_error:.4f} m)"
                ),
            )

        if xy_error > self.config.placement_xy_tolerance_m:
            return PlacementVerificationResult(
                outcome=PlacementOutcome.PLACEMENT_FAILED,
                xy_error_m=xy_error,
                z_error_m=z_error,
                speed_m_s=pose.speed_m_s,
                resting_on_support=True,
                carried_by_gripper=False,
                reason=(
                    f"Object '{object_name}' outside destination tolerance "
                    f"(xy_error={xy_error:.4f} m > {self.config.placement_xy_tolerance_m:.4f} m)"
                ),
            )

        return PlacementVerificationResult(
            outcome=PlacementOutcome.PLACEMENT_SUCCESS,
            xy_error_m=xy_error,
            z_error_m=z_error,
            speed_m_s=pose.speed_m_s,
            resting_on_support=True,
            carried_by_gripper=False,
            reason=(
                f"Placed '{object_name}' cleanly on support "
                f"(xy_err={xy_error:.4f} m, z_err={z_error:.4f} m, speed={pose.speed_m_s:.4f} m/s)"
            ),
        )
