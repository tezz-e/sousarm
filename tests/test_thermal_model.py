"""Unit tests for coupled thermal-fluid foam state equation."""

from sousarm.config import ThermalConfig
from sousarm.sim.thermal_model import ThermalFoamModel


def test_burner_on_raises_foam():
    m = ThermalFoamModel(ThermalConfig())
    m.reset(initial_height_m=0.025, knob_normalized=1.0)
    for _ in range(50):
        m.step(dt=0.1, knob_normalized=1.0, stir_tip_speed_mps=0.0)
    assert m.state.foam_height_m > 0.05


def test_burner_off_cools_and_sinks_foam():
    m = ThermalFoamModel(ThermalConfig())
    m.reset(initial_height_m=0.095, knob_normalized=0.0)
    for _ in range(100):
        m.step(dt=0.1, knob_normalized=0.0, stir_tip_speed_mps=0.0)
    assert m.state.foam_height_m < 0.080


def test_stirring_knocks_down_foam_while_heating():
    cfg = ThermalConfig()
    m_nostir = ThermalFoamModel(cfg)
    m_stir = ThermalFoamModel(cfg)
    m_nostir.reset(0.050, 1.0)
    m_stir.reset(0.050, 1.0)
    for _ in range(40):
        m_nostir.step(dt=0.1, knob_normalized=1.0, stir_tip_speed_mps=0.0)
        m_stir.step(dt=0.1, knob_normalized=1.0, stir_tip_speed_mps=0.10)
    assert m_stir.state.foam_height_m < m_nostir.state.foam_height_m
