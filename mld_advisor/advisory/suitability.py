"""
Part B - the wealth advisor's desk (Decisions 9-14).

Builds a real-world ScenarioSet from the shared simulator, runs every
strategy through it, and produces a comparison table (pre-tax and post-tax)
plus credit stress results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..config import ProjectConfig
from ..models.curves import FlatCurve
from ..products.instruments import PrincipalProtectedMLD
from ..risk.credit import ReducedFormCreditModel
from ..risk.metrics import RiskMetrics
from ..simulation.gbm import GBMTerminalSimulator
from .strategies import (DIYProtectedStrategy, ETFOnlyStrategy, InvestmentStrategy,
                         MLDStrategy, ScenarioSet, StrategyOutcome)
from .tax import IndianTaxEngine


class SuitabilityAnalyzer:
    def __init__(self, cfg: ProjectConfig, note: PrincipalProtectedMLD,
                 simulator: GBMTerminalSimulator):
        self.cfg = cfg
        self.note = note
        self.sim = simulator
        self.tax = IndianTaxEngine(cfg.client)
        self.credit = ReducedFormCreditModel(cfg.market.issuer_spread, cfg.credit.recovery_rate)
        self.metrics = RiskMetrics(cfg.sim.confidence)
        rf = FlatCurve.from_par_yield(cfg.market.gsec_yield_3y).rate
        # Decision 10: real-world expected total return = risk-free + equity risk premium
        self.mu = rf + cfg.market.equity_risk_premium

    # ---------- scenarios ----------
    def build_scenarios(self, force_default: bool = False) -> ScenarioSet:
        m, T = self.cfg.market, self.cfg.product.tenor_years
        n = self.sim.n_paths
        rng = np.random.default_rng(self.cfg.sim.seed + 1)  # independent stream (no wrong-way risk)
        defaults = (np.ones(n, dtype=bool) if force_default
                    else self.credit.simulate_defaults(n, T, rng))
        return ScenarioSet(
            price_growth=self.sim.real_world_price_growth(self.mu, m.dividend_yield),
            total_return_growth=self.sim.real_world_total_return_growth(self.mu),
            issuer_default=defaults,
            horizon=T,
        )

    def strategies(self, recovery: float | None = None) -> list[InvestmentStrategy]:
        c, m, p = self.cfg.client, self.cfg.market, self.cfg.product
        rec = self.cfg.credit.recovery_rate if recovery is None else recovery
        return [
            MLDStrategy(c.investment, self.tax, self.note, rec),
            DIYProtectedStrategy(c.investment, self.tax, m.fd_rate, p.capital_protection,
                                 p.tenor_years, m.etf_expense_ratio),
            ETFOnlyStrategy(c.investment, self.tax, m.etf_expense_ratio),
        ]

    # ---------- analysis ----------
    def run(self) -> tuple[pd.DataFrame, list[StrategyOutcome]]:
        scen = self.build_scenarios()
        inv = self.cfg.client.investment
        rows, outcomes = [], []
        for strat in self.strategies():
            out = strat.terminal_values(scen)
            outcomes.append(out)
            for label, values in (("pre-tax", out.pre_tax), ("post-tax", out.post_tax)):
                rep = self.metrics.evaluate(values / inv - 1.0)
                rows.append({"strategy": out.name, "basis": label, **rep.as_dict()})
        df = pd.DataFrame(rows)
        return df, outcomes

    def credit_summary(self) -> dict:
        T = self.cfg.product.tenor_years
        inv = self.cfg.client.investment
        return {
            "hazard_rate": self.credit.hazard,
            "pd_over_tenor": self.credit.default_probability(T),
            "recovery_rate": self.cfg.credit.recovery_rate,
            "client_value_on_default": inv * self.cfg.credit.recovery_rate,
            "client_value_on_default_zero_recovery": 0.0,
            "note": "Spread-implied (risk-neutral) PD overstates real-world PD -> conservative.",
        }

    def breakeven_participation(self, upper: float = 5.0) -> float | None:
        """Participation at which the MLD's mean post-tax value equals the DIY
        alternative's. Reuses the SAME scenarios for every trial value (CRN).

        Mean post-tax MLD value is monotone increasing in participation, so the
        root is unique and bracketed: Brent's method finds it to 1e-6 instead of
        reading it off a coarse grid. Returns None if even `upper` is not enough.
        """
        scen = self.build_scenarios()
        inv = self.cfg.client.investment
        diy = self.strategies()[1].terminal_values(scen).post_tax.mean()
        floor = self.note.bond.face
        upside = np.maximum(scen.price_growth - self.note.call.strike, 0.0)
        rec = self.cfg.credit.recovery_rate

        def gap(p: float) -> float:
            pre = np.where(scen.issuer_default, rec * inv, inv * (floor + p * upside))
            return float(self.tax.after_tax_mld(pre, inv).mean() - diy)

        if gap(0.0) >= 0:
            return 0.0
        if gap(upper) < 0:
            return None
        return float(brentq(gap, 0.0, upper, xtol=1e-6))
