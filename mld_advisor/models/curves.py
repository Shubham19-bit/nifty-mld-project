"""
Discount curves (Decision 3).

The MLD's bond leg has ONE cash flow at maturity, so a single flat rate at the
3-year point is sufficient - a bootstrapped term structure only matters for
instruments with many cash flows.

Rates are stored as CONTINUOUSLY compounded so that every formula in the
project (Black-Scholes, GBM, discounting) uses the same convention. Indian
G-sec yields are quoted with semi-annual compounding, so they are converted.
"""
from __future__ import annotations

import math

import numpy as np


class FlatCurve:
    """Flat, continuously compounded zero curve."""

    def __init__(self, rate_cc: float):
        self.rate = float(rate_cc)

    @classmethod
    def from_par_yield(cls, par_yield: float, compounding_freq: int = 2) -> "FlatCurve":
        # G-secs pay semi-annual coupons -> y quoted with freq = 2.
        # Approximation: par yield ~ zero yield at 3y (difference is a few bp).
        return cls(compounding_freq * math.log1p(par_yield / compounding_freq))

    def discount_factor(self, t: float | np.ndarray) -> float | np.ndarray:
        return np.exp(-self.rate * np.asarray(t, dtype=float))

    def shifted(self, bp: float) -> "FlatCurve":
        """Parallel shift, used for bump-and-revalue rate sensitivity (DV01)."""
        return FlatCurve(self.rate + bp * 1e-4)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(rate_cc={self.rate:.4%})"


class CreditAdjustedCurve(FlatCurve):
    """Issuer funding curve = risk-free curve + issuer credit spread.

    Applied to the BOND leg only: the issuer buys the option hedge from the
    market at the risk-free rate, while its own funding level determines how
    cheaply it can 'borrow' the protected principal (the funding benefit).
    """

    def __init__(self, base: FlatCurve, spread: float):
        self.base = base
        self.spread = float(spread)
        super().__init__(base.rate + self.spread)

    def shifted(self, bp: float) -> "CreditAdjustedCurve":
        return CreditAdjustedCurve(self.base.shifted(bp), self.spread)
