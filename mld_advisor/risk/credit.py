"""
Reduced-form (hazard-rate) issuer credit model (Decision 14).

The SAME spread used to discount the bond leg is converted into a default
probability, so pricing (Part A) and client risk (Part B) are consistent:

    hazard  lambda ~= spread / (1 - recovery)          (credit triangle)
    PD(T)   = 1 - exp(-lambda * T)

Notes / assumptions (state these in interviews):
* Spread-implied PDs are RISK-NEUTRAL: they contain a risk premium, so they
  overstate real-world default rates -> conservative against the MLD.
* Default is assumed independent of the Nifty path (no wrong-way risk). In
  reality NBFC stress and equity crashes are correlated (2018), so this is a
  known limitation.
* Recovery is paid at maturity as a fraction of notional (simplification).
"""
from __future__ import annotations

import numpy as np


class ReducedFormCreditModel:
    def __init__(self, spread: float, recovery_rate: float):
        if not 0 <= recovery_rate < 1:
            raise ValueError("recovery_rate must be in [0, 1)")
        self.spread = spread
        self.recovery = recovery_rate
        self.hazard = spread / (1.0 - recovery_rate)

    def default_probability(self, horizon: float) -> float:
        return float(-np.expm1(-self.hazard * horizon))

    def simulate_defaults(self, n_paths: int, horizon: float, rng: np.random.Generator) -> np.ndarray:
        """Boolean mask of paths where the issuer defaults before maturity.

        CPU note: comparing U < PD is equivalent to drawing exponential default
        times and testing tau < T, but avoids a log() per path.
        """
        return rng.random(n_paths) < self.default_probability(horizon)
