"""Sanity tests - run with:  python -m pytest -q"""
import numpy as np
import pytest

from mld_advisor.config import ProjectConfig
from mld_advisor.models.black_scholes import BlackScholesModel
from mld_advisor.models.curves import FlatCurve
from mld_advisor.pricing import Structurer
from mld_advisor.risk.credit import ReducedFormCreditModel
from mld_advisor.risk.metrics import RiskMetrics
from mld_advisor.simulation.gbm import GBMTerminalSimulator

CFG = ProjectConfig()


def test_put_call_parity():
    m = BlackScholesModel(0.065, 0.013, 0.16)
    S, K, T = 1.0, 1.05, 3.0
    lhs = m.call_price(S, K, T) - m.put_price(S, K, T)
    rhs = S * np.exp(-0.013 * T) - K * np.exp(-0.065 * T)
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_implied_vol_round_trip():
    m = BlackScholesModel(0.065, 0.013, 0.183)
    px = float(m.call_price(1.0, 1.0, 2.0))
    assert BlackScholesModel.implied_vol(px, 1.0, 1.0, 2.0, 0.065, 0.013) == pytest.approx(0.183, abs=1e-8)


def test_par_yield_conversion():
    # 6.5% semi-annual -> continuous is slightly lower
    assert FlatCurve.from_par_yield(0.065).rate == pytest.approx(2 * np.log(1.0325))


def test_participation_reprices_to_issue_price_less_margin():
    note, res = Structurer(CFG).run()
    assert res.note_pv == pytest.approx(1 - CFG.product.issuer_margin, abs=1e-12)


def test_monte_carlo_matches_black_scholes():
    s = Structurer(CFG)
    note, _ = s.run()
    sim = GBMTerminalSimulator(CFG.market.implied_vol, CFG.product.tenor_years, 400_000, seed=7)
    mc = s.validate_with_mc(sim, note)
    assert abs(mc["mc_call"] - mc["bs_call"]) < 4 * mc["mc_std_error"]


def test_dv01_bump_matches_analytic():
    _, res = Structurer(CFG).run()
    assert res.dv01_bump == pytest.approx(res.dv01_analytic, rel=2e-2)


def test_grid_matches_scalar_solver():
    s = Structurer(CFG)
    _, res = s.run()
    g = s.participation_grid(np.array([CFG.market.implied_vol]), np.array([CFG.market.issuer_spread]))
    assert g[0, 0] == pytest.approx(res.participation, rel=1e-10)


def test_es_at_least_var():
    r = np.random.default_rng(0).standard_t(4, 200_000) * 0.1
    rm = RiskMetrics(0.95)
    assert rm.expected_shortfall(r) >= rm.value_at_risk(r)


def test_credit_triangle():
    c = ReducedFormCreditModel(0.02, 0.4)
    assert c.hazard == pytest.approx(0.02 / 0.6)
    assert c.default_probability(3) == pytest.approx(1 - np.exp(-3 * 0.02 / 0.6))


def test_breakeven_participation_equalises_post_tax_means():
    from mld_advisor.advisory.suitability import SuitabilityAnalyzer
    s = Structurer(CFG)
    note, _ = s.run()
    sim = GBMTerminalSimulator(CFG.market.implied_vol, CFG.product.tenor_years, 100_000, seed=3)
    a = SuitabilityAnalyzer(CFG, note, sim)
    p = a.breakeven_participation()
    assert p is not None and 0 < p < 5
    scen = a.build_scenarios()
    inv = CFG.client.investment
    diy = a.strategies()[1].terminal_values(scen).post_tax.mean()
    upside = np.maximum(scen.price_growth - note.call.strike, 0.0)
    pre = np.where(scen.issuer_default, CFG.credit.recovery_rate * inv, inv * (1 + p * upside))
    assert a.tax.after_tax_mld(pre, inv).mean() == pytest.approx(diy, rel=1e-6)
