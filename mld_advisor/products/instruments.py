"""
Instrument hierarchy (Decisions 1, 2, 7).

    Instrument (ABC)
    |-- ZeroCouponBond
    |-- EuropeanCall
    `-- PrincipalProtectedMLD   (composition: has-a ZeroCouponBond + has-a EuropeanCall)

All instruments are priced per 1 unit of notional and expressed in terms of
'growth' g = S_T / S_0 of the Nifty 50 PRICE index (MLDs reference the price
index, not the total-return index, so the client forgoes dividends).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..models.black_scholes import BlackScholesModel
from ..models.curves import FlatCurve


class Instrument(ABC):
    maturity: float

    @abstractmethod
    def payoff(self, growth: np.ndarray) -> np.ndarray:
        """Cash paid at maturity per unit notional, given index growth S_T/S_0."""

    @abstractmethod
    def present_value(self) -> float:
        """Model value today per unit notional."""


class ZeroCouponBond(Instrument):
    def __init__(self, face: float, maturity: float, curve: FlatCurve):
        self.face = face
        self.maturity = maturity
        self.curve = curve

    def payoff(self, growth: np.ndarray) -> np.ndarray:
        return np.full_like(growth, self.face, dtype=float)

    def present_value(self) -> float:
        return float(self.face * self.curve.discount_factor(self.maturity))


class EuropeanCall(Instrument):
    """Call on index growth with strike expressed as moneyness (1.0 = ATM)."""

    def __init__(self, strike: float, maturity: float, model: BlackScholesModel):
        self.strike = strike
        self.maturity = maturity
        self.model = model

    def payoff(self, growth: np.ndarray) -> np.ndarray:
        return np.maximum(growth - self.strike, 0.0)

    def present_value(self) -> float:
        return float(self.model.call_price(1.0, self.strike, self.maturity))

    def delta(self) -> float:
        return float(self.model.call_delta(1.0, self.strike, self.maturity))

    def vega(self) -> float:
        return float(self.model.vega(1.0, self.strike, self.maturity))

    def gamma(self) -> float:
        return float(self.model.gamma(1.0, self.strike, self.maturity))

    def rho(self) -> float:
        return float(self.model.call_rho(1.0, self.strike, self.maturity))


@dataclass
class PrincipalProtectedMLD(Instrument):
    """Payoff per unit notional:  protection + participation * max(g - K, 0)."""

    bond: ZeroCouponBond
    call: EuropeanCall
    participation: float

    @property
    def maturity(self) -> float:  # type: ignore[override]
        return self.bond.maturity

    def payoff(self, growth: np.ndarray) -> np.ndarray:
        return self.bond.payoff(growth) + self.participation * self.call.payoff(growth)

    def present_value(self) -> float:
        return self.bond.present_value() + self.participation * self.call.present_value()

    # ---------- Decision 7: closed-form participation ----------
    @staticmethod
    def solve_participation(bond: ZeroCouponBond, call: EuropeanCall, issuer_margin: float) -> float:
        """Note PV is LINEAR in participation, so no root-finder is needed:
            1 - margin = PV_bond + p * PV_call   =>   p = (1 - margin - PV_bond) / PV_call
        """
        option_budget = 1.0 - issuer_margin - bond.present_value()
        if option_budget <= 0:
            raise ValueError(
                "Bond leg costs more than the available budget: rates/spread too low "
                "or margin too high to offer full capital protection."
            )
        return option_budget / call.present_value()

    @classmethod
    def structure(cls, bond: ZeroCouponBond, call: EuropeanCall, issuer_margin: float) -> "PrincipalProtectedMLD":
        return cls(bond, call, cls.solve_participation(bond, call, issuer_margin))
