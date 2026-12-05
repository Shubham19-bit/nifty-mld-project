"""
Part A - the structurer's desk (Decisions 2-8).

Structurer builds the note from config, solves the participation rate,
computes note-level risk, validates Black-Scholes with Monte Carlo and
produces vectorised sensitivity grids.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .config import ProjectConfig
from .models.black_scholes import BlackScholesModel
from .models.curves import CreditAdjustedCurve, FlatCurve
from .products.instruments import EuropeanCall, PrincipalProtectedMLD, ZeroCouponBond
from .simulation.gbm import GBMTerminalSimulator, MCEstimate


@dataclass(frozen=True)
class StructuringResult:
    participation: float
    bond_pv: float
    call_pv: float
    note_pv: float
    issuer_margin: float
    risk_free_cc: float
    issuer_funding_cc: float
    # risk per Rs 100 notional
    delta_per_1pct: float     # Rs change for a 1% Nifty move
    gamma_per_1pct: float     # change in delta_per_1pct for a further 1% move
    vega_per_volpt: float     # Rs change for +1 vol point
    dv01_bump: float          # Rs change for +1bp parallel rates (bump & revalue)
    dv01_analytic: float      # same, analytic cross-check

    def as_dict(self) -> dict:
        return asdict(self)


class Structurer:
    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        m, p = cfg.market, cfg.product
        self.rf_curve = FlatCurve.from_par_yield(m.gsec_yield_3y)
        self.funding_curve = CreditAdjustedCurve(self.rf_curve, m.issuer_spread)
        self.model = BlackScholesModel(self.rf_curve.rate, m.dividend_yield, m.implied_vol)

    # ---------- build ----------
    def _build(self, rf_curve: FlatCurve, funding_curve: FlatCurve,
               vol: float | None = None) -> PrincipalProtectedMLD:
        p, m = self.cfg.product, self.cfg.market
        model = BlackScholesModel(rf_curve.rate, m.dividend_yield, vol or m.implied_vol)
        bond = ZeroCouponBond(p.capital_protection, p.tenor_years, funding_curve)
        call = EuropeanCall(p.strike_moneyness, p.tenor_years, model)
        return PrincipalProtectedMLD.structure(bond, call, p.issuer_margin)

    def build_note(self) -> PrincipalProtectedMLD:
        return self._build(self.rf_curve, self.funding_curve)

    # ---------- price + risk ----------
    def run(self) -> tuple[PrincipalProtectedMLD, StructuringResult]:
        note = self.build_note()
        p = note.participation
        T = self.cfg.product.tenor_years

        # DV01: hold the TRADED participation fixed, bump all rates +1bp, reprice.
        bumped_rf = self.rf_curve.shifted(1.0)
        bumped_fund = self.funding_curve.shifted(1.0)
        bumped_model = BlackScholesModel(bumped_rf.rate, self.model.q, self.model.sigma)
        pv_up = (ZeroCouponBond(note.bond.face, T, bumped_fund).present_value()
                 + p * EuropeanCall(note.call.strike, T, bumped_model).present_value())
        dv01_bump = 100 * (pv_up - note.present_value())
        dv01_analytic = 100 * 1e-4 * (-T * note.bond.present_value() + p * note.call.rho())

        res = StructuringResult(
            participation=p,
            bond_pv=note.bond.present_value(),
            call_pv=note.call.present_value(),
            note_pv=note.present_value(),
            issuer_margin=self.cfg.product.issuer_margin,
            risk_free_cc=self.rf_curve.rate,
            issuer_funding_cc=self.funding_curve.rate,
            delta_per_1pct=100 * p * note.call.delta() * 0.01,
            gamma_per_1pct=100 * p * note.call.gamma() * 0.01 * 0.01,
            vega_per_volpt=100 * p * note.call.vega() * 0.01,
            dv01_bump=dv01_bump,
            dv01_analytic=dv01_analytic,
        )
        return note, res

    # ---------- Decision 6: Monte Carlo validation ----------
    def validate_with_mc(self, sim: GBMTerminalSimulator, note: PrincipalProtectedMLD,
                         n_paths: int | None = None) -> dict:
        r, q, T = self.rf_curve.rate, self.model.q, self.cfg.product.tenor_years
        est: MCEstimate = sim.streaming_price(note.call.payoff, drift=r - q,
                                              discount_factor=float(np.exp(-r * T)),
                                              n_paths=n_paths)
        bs = note.call.present_value()
        lo, hi = est.ci95
        return {"bs_call": bs, "mc_call": est.price, "mc_std_error": est.std_error,
                "ci95_low": lo, "ci95_high": hi, "bs_inside_ci95": lo <= bs <= hi,
                "n_paths": est.n_paths}

    def convergence_study(self, sim: GBMTerminalSimulator, note: PrincipalProtectedMLD,
                          path_counts=(1_000, 5_000, 20_000, 100_000, 500_000, 2_000_000)) -> list[dict]:
        return [self.validate_with_mc(sim, note, n) for n in path_counts]

    # ---------- vectorised sensitivity grids (no Python loops) ----------
    def participation_grid(self, vols: np.ndarray, spreads: np.ndarray) -> np.ndarray:
        """Rows = spreads, cols = vols. Pure NumPy broadcasting."""
        p, m = self.cfg.product, self.cfg.market
        T, K = p.tenor_years, p.strike_moneyness
        vols = np.asarray(vols)[None, :]
        spreads = np.asarray(spreads)[:, None]
        call = BlackScholesModel(self.rf_curve.rate, m.dividend_yield, vols).call_price(1.0, K, T)
        bond = p.capital_protection * np.exp(-(self.rf_curve.rate + spreads) * T)
        budget = 1.0 - p.issuer_margin - bond
        return np.where(budget > 0, budget / call, np.nan)
