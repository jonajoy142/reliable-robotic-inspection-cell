"""M14 diagnostic precision evaluation and error-budget instrumentation."""

from evaluation.error_budget import (
    WAYPOINT_STAGES,
    CalibrationChainError,
    ContactStateSnapshot,
    FixtureErrorBudgetInstrumentor,
    TrialErrorBudget,
    WaypointErrorRecord,
    decompose_trial_error_budget,
)

__all__ = [
    "WAYPOINT_STAGES",
    "CalibrationChainError",
    "ContactStateSnapshot",
    "FixtureErrorBudgetInstrumentor",
    "TrialErrorBudget",
    "WaypointErrorRecord",
    "decompose_trial_error_budget",
]
