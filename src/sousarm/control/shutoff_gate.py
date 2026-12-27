"""Strict post-shutoff verification gate for SousArm101 alerts.

Prevents contradictory alerts like posting ``BoilOverPrevented`` when the knob
is still turned on, coil glow is still detected, or milk foam is still above the
boil-over threshold.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShutoffVerification:
    verified: bool
    alert_name: str
    alert_severity: str
    description: str
    reasons: tuple[str, ...]


def evaluate_shutoff_gate(
    final_knob_deg: float,
    coil_glow_detected: bool,
    foam_before_pct: float,
    foam_after_pct: float,
    foam_settled: bool,
    max_knob_deg: float = 5.0,
    non_knob_contacts: int | None = None,
    max_foam_pct: float = 30.0,
) -> ShutoffVerification:
    """Return ``BoilOverPrevented`` ONLY when every post-shutoff check passes."""
    reasons: list[str] = []
    if float(final_knob_deg) > max_knob_deg:
        reasons.append(f"knob still at {final_knob_deg:.1f}° (> {max_knob_deg:.0f}°)")
    if coil_glow_detected:
        reasons.append("burner coil glow still detected")
    if not foam_settled:
        reasons.append(f"foam not settled below {max_foam_pct:.0f}% ({foam_after_pct:.0f}%)")
    if non_knob_contacts is not None and non_knob_contacts > 0:
        reasons.append(f"{non_knob_contacts} unintended collision(s)")

    if not reasons:
        lines = [
            f"Knob: 90° → {final_knob_deg:.1f}° (OFF)",
            "Burner coil glow: OFF",
            f"Milk foam: {foam_before_pct:.0f}% → {foam_after_pct:.0f}% (settled below {max_foam_pct:.0f}%)",
            "Controller: MJX Contact-RL (local twin)",
        ]
        if non_knob_contacts is not None:
            lines.append(f"Unintended contacts: {non_knob_contacts}")
        return ShutoffVerification(
            verified=True,
            alert_name="BoilOverPrevented",
            alert_severity="info",
            description="\n".join(lines),
            reasons=(),
        )

    lines = [
        f"Shutoff unverified: {'; '.join(reasons)}.",
        f"Knob: {final_knob_deg:.1f}° | Coil glow: {'ON' if coil_glow_detected else 'OFF'} | Foam: {foam_before_pct:.0f}% → {foam_after_pct:.0f}%",
        "Controller: MJX Contact-RL (local twin)",
    ]
    return ShutoffVerification(
        verified=False,
        alert_name="ShutoffUnverified",
        alert_severity="critical",
        description="\n".join(lines),
        reasons=tuple(reasons),
    )
