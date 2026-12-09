"""M19 fixture-placement behavior tree.

Mission: Observe -> Localise -> Gate -> Grasp -> Transit -> Place -> Verify, with
deterministic recovery subtrees: ``reobserve`` (transient noise / missed view),
``recalibrate`` (marker drift) and ``stop`` (FAILED_SAFE_STOP). No learned control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from task_execution.blackboard import Blackboard
from task_execution.bt import (
    Action,
    Condition,
    Fallback,
    Node,
    RetryUntilSuccess,
    Sequence,
    Status,
    run_tree,
)

SUCCESS = "SUCCESS"
SAFE_STOP = "FAILED_SAFE_STOP"


@dataclass(frozen=True)
class Observation:
    found: bool
    sigma_mm: float | None = None  # pose uncertainty if the estimator provides it
    marker_residual_mm: float | None = None  # marker vs calibrated T_fixture_marker
    n_obs: int = 1  # measurements fused into sigma_mm (M20 information filter)


@dataclass(frozen=True)
class TreeConfig:
    max_sigma_mm: float = 0.5
    drift_threshold_mm: float = 1.0
    max_reobserve: int = 3
    max_recalibrate: int = 1
    max_grasp_retries: int = 1
    max_place_retries: int = 1  # re-grasp + re-place after in-hand slip


class FixtureOps(Protocol):
    def observe(self) -> None: ...
    def localise(self) -> Observation: ...
    def grasp(self) -> tuple[bool, str]: ...
    def transit(self) -> tuple[bool, str]: ...
    def place(self) -> tuple[bool, str]: ...
    def verify(self) -> tuple[bool, str]: ...
    def release_and_retreat(self) -> None: ...
    def recalibrate(self) -> bool: ...
    def safe_halt(self) -> None: ...


def _stage(name: str, call, ok_msg_fault: str) -> Action:
    def _fn(bb: Blackboard) -> Status:
        ok, reason = call()
        if ok:
            return Status.SUCCESS
        low = reason.lower()
        fault = ok_msg_fault
        for prefix, name in (("missed grasp", "missed_grasp"), ("slip", "slip"), ("jam", "jam")):
            if low.startswith(prefix):
                fault = name
        bb.set("fault", fault)
        bb.set("fail_reason", reason)
        return Status.FAILURE

    return Action(name, _fn)


def build_fixture_tree(ops: FixtureOps, cfg: TreeConfig | None = None) -> Node:
    cfg = cfg or TreeConfig()

    def _observe(bb):
        ops.observe()
        return Status.SUCCESS

    def _localise(bb):
        obs = ops.localise()
        bb.set("observation", obs)
        if not obs.found:
            bb.set("fault", "missing")
            bb.set("fail_reason", "pose not found")
            return Status.FAILURE
        return Status.SUCCESS

    def _gate(bb):
        obs: Observation = bb.require("observation")
        if obs.marker_residual_mm is not None and obs.marker_residual_mm > cfg.drift_threshold_mm:
            bb.set("fault", "drift")
            bb.set("fail_reason", f"marker residual {obs.marker_residual_mm:.2f} mm")
            return Status.FAILURE
        if obs.sigma_mm is not None and obs.sigma_mm > cfg.max_sigma_mm:
            bb.set("fault", "noisy")
            bb.set("fail_reason", f"sigma {obs.sigma_mm:.2f} mm")
            return Status.FAILURE
        bb.set("fault", None)
        return Status.SUCCESS

    def perceive() -> Node:
        return Sequence("Perceive", [Action("Observe", _observe), Action("Localise", _localise), Action("Gate", _gate)])

    def _recalibrate(bb):
        if bb.incr("recalibrations") > cfg.max_recalibrate or not ops.recalibrate():
            bb.set("fail_reason", "recalibration failed or budget exhausted")
            return Status.FAILURE
        return Status.SUCCESS

    def perceive_with_recovery() -> Node:
        return Fallback(
            "PerceiveWithRecovery",
            [
                perceive(),
                Sequence(
                    "RecalibrateSubtree",
                    [
                        Condition("IsDrift", lambda bb: bb.get("fault") == "drift"),
                        Action("Recalibrate", _recalibrate),
                        perceive(),
                    ],
                ),
                RetryUntilSuccess(
                    "ReobserveSubtree",
                    Sequence(
                        "ReobserveSeq",
                        [
                            Condition("IsTransient", lambda bb: bb.get("fault") in ("missing", "noisy")),
                            perceive(),
                        ],
                    ),
                    cfg.max_reobserve,
                    "reobserve_attempts",
                ),
            ],
        )

    def _release(bb):
        ops.release_and_retreat()
        return Status.SUCCESS

    def _put_back(bb):
        # Slipped part is still in hand: set it down at the pick spot, not wherever the arm happens to be.
        getattr(ops, "put_back", ops.release_and_retreat)()
        return Status.SUCCESS

    def grasp_with_recovery() -> Node:
        return Fallback(
            "GraspWithRecovery",
            [
                _stage("Grasp", ops.grasp, "motion"),
                Sequence(
                    "RegraspSubtree",
                    [
                        Condition(
                            "CanRegrasp",
                            lambda bb: bb.get("fault") == "missed_grasp" and bb.get("grasp_retries", 0) < cfg.max_grasp_retries,
                        ),
                        Action("CountRegrasp", lambda bb: (bb.incr("grasp_retries"), Status.SUCCESS)[1]),
                        Action("ReleaseRetreat", _release),
                        perceive_with_recovery(),
                        _stage("Regrasp", ops.grasp, "motion"),
                    ],
                ),
            ],
        )

    def place_with_recovery() -> Node:
        """Slip while placing -> release, re-perceive, re-grasp, re-place (bounded). Jam/force -> safe stop."""
        return Fallback(
            "PlaceWithRecovery",
            [
                _stage("Place", ops.place, "motion"),
                Sequence(
                    "ReplaceSubtree",
                    [
                        Condition(
                            "CanReplace",
                            lambda bb: bb.get("fault") == "slip" and bb.get("place_retries", 0) < cfg.max_place_retries,
                        ),
                        Action("CountReplace", lambda bb: (bb.incr("place_retries"), Status.SUCCESS)[1]),
                        Action("PutBack", _put_back),
                        perceive_with_recovery(),
                        grasp_with_recovery(),
                        _stage("Transit", ops.transit, "motion"),
                        _stage("Place", ops.place, "motion"),
                    ],
                ),
            ],
        )

    def _verified(bb):
        ok, reason = ops.verify()
        if not ok:
            bb.set("fault", "verify_failed")
            bb.set("fail_reason", reason)
            return Status.FAILURE
        bb.set("outcome", SUCCESS)
        return Status.SUCCESS

    mission = Sequence(
        "Mission",
        [
            perceive_with_recovery(),
            grasp_with_recovery(),
            _stage("Transit", ops.transit, "motion"),
            place_with_recovery(),
            Action("Verify", _verified),
        ],
    )

    def _safe_stop(bb):
        ops.safe_halt()
        bb.set("outcome", SAFE_STOP)
        return Status.FAILURE

    return Fallback("Root", [mission, Action("SafeStop", _safe_stop)])


def run_fixture_mission(ops: FixtureOps, cfg: TreeConfig | None = None):
    """Run the tree once; returns (outcome, blackboard, trace)."""
    bb = Blackboard()
    _, trace = run_tree(build_fixture_tree(ops, cfg), bb)
    return bb.get("outcome", SAFE_STOP), bb, trace
