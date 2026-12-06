"""Safety policies and deterministic sorting-bin verification."""

from __future__ import annotations

BIN_NAMES: dict[str, str] = {
    "PASS": "pass_bin",
    "DEFECT": "defect_bin",
    "UNCERTAIN": "uncertain_bin",
}

BIN_CENTERS_XY: dict[str, tuple[float, float]] = {
    "PASS": (0.27, 0.305),
    "DEFECT": (0.45, 0.305),
    "UNCERTAIN": (0.63, 0.305),
}

BIN_SLOT_OFFSETS: tuple[tuple[float, float], ...] = (
    (0.0, 0.060),
    (0.0, 0.0),
    (0.0, -0.060),
)


def enforce_inspection_safety_policy(
    raw_decision: str,
    normal_probability: float,
    crack_probability: float,
    crack_threshold: float = 0.70,
    normal_min_probability: float = 0.70,
) -> str:
    """Verify CNN decision against strict safety thresholds.

    Guarantees that ambiguous or out-of-range predictions are never elevated to PASS.
    """
    if crack_probability >= crack_threshold:
        return "DEFECT"
    if (
        raw_decision == "PASS"
        and normal_probability >= normal_min_probability
        and crack_probability < crack_threshold
    ):
        return "PASS"
    return "UNCERTAIN"


def resolve_sort_destination(decision: str) -> tuple[str, tuple[float, float]]:
    """Map an inspection decision to ``(bin_name, (bin_x_m, bin_y_m))``.

    Any unknown or ambiguous decision falls back safely to ``uncertain_bin``.
    """
    normalized = decision if decision in BIN_CENTERS_XY else "UNCERTAIN"
    if normalized != decision:
        normalized = "UNCERTAIN"
    return BIN_NAMES[normalized], BIN_CENTERS_XY[normalized]


def allocate_bin_slot(
    decision: str,
    bin_counts: dict[str, int],
) -> tuple[str, tuple[float, float]]:
    """Return ``(bin_name, slot_xy)`` using non-overlapping Y slots inside each bin."""
    normalized = decision if decision in BIN_CENTERS_XY else "UNCERTAIN"
    bin_name, (bx, by) = resolve_sort_destination(normalized)
    count = bin_counts.get(normalized, 0)
    dx, dy = BIN_SLOT_OFFSETS[count % len(BIN_SLOT_OFFSETS)]
    bin_counts[normalized] = count + 1
    return bin_name, (round(bx + dx, 4), round(by + dy, 4))


def get_alternate_bin_slots(
    decision: str,
    primary_xy: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    """Return remaining slots in the same sorting bin, closest/highest-clearance first."""
    normalized = decision if decision in BIN_CENTERS_XY else "UNCERTAIN"
    _, (bx, by) = resolve_sort_destination(normalized)
    # Order from closest (-0.060 m) to middle (0.000 m) to farthest (+0.060 m).
    candidates = (
        (round(bx, 4), round(by - 0.060, 4)),
        (round(bx, 4), round(by, 4)),
        (round(bx, 4), round(by + 0.060, 4)),
    )
    return tuple(slot for slot in candidates if slot != (round(primary_xy[0], 4), round(primary_xy[1], 4)))
