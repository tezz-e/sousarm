"""Tests for strict BoilOverPrevented vs ShutoffUnverified alert gating."""

from __future__ import annotations

from sousarm.control.shutoff_gate import evaluate_shutoff_gate


def test_all_checks_pass_posts_boil_over_prevented() -> None:
    res = evaluate_shutoff_gate(
        final_knob_deg=1.2,
        coil_glow_detected=False,
        foam_before_pct=51.0,
        foam_after_pct=21.0,
        foam_settled=True,
        non_knob_contacts=0,
    )
    assert res.verified
    assert res.alert_name == "BoilOverPrevented"
    assert "Unintended contacts: 0" in res.description
    assert "{" not in res.description
    for line in res.description.splitlines():
        if line.startswith("Controller:"):
            assert len(line) <= 45, f"Controller line too long for Cyberwave toast: {line!r}"


def test_knob_left_on_blocks_success_alert() -> None:
    res = evaluate_shutoff_gate(
        final_knob_deg=42.0,
        coil_glow_detected=False,
        foam_before_pct=51.0,
        foam_after_pct=21.0,
        foam_settled=True,
    )
    assert not res.verified
    assert res.alert_name == "ShutoffUnverified"
    assert res.alert_severity == "critical"
    assert any("knob" in r for r in res.reasons)


def test_coil_glow_or_high_foam_blocks_success_alert() -> None:
    r_coil = evaluate_shutoff_gate(0.5, True, 51.0, 21.0, True)
    assert not r_coil.verified and r_coil.alert_name == "ShutoffUnverified"

    r_foam = evaluate_shutoff_gate(0.5, False, 51.0, 35.9, False)
    assert not r_foam.verified and r_foam.alert_name == "ShutoffUnverified"

    r_col = evaluate_shutoff_gate(0.5, False, 51.0, 21.0, True, non_knob_contacts=3)
    assert not r_col.verified and r_col.alert_name == "ShutoffUnverified"
    for r in (r_coil, r_foam, r_col):
        for line in r.description.splitlines():
            if line.startswith("Controller:"):
                assert len(line) <= 45, f"ShutoffUnverified Controller line too long: {line!r}"
