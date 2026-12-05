"""
Black-Scholes-Merton model with continuous dividend yield (Decision 4).

Every method is fully vectorised: pass NumPy arrays for any argument and the
result broadcasts. This is what lets the sensitivity grids (vol x spread)
run with zero Python loops.

CPU notes
---------
* scipy.special.ndtr is used for N(x): it is a thin C ufunc and several times
  faster than scipy.stats.norm.cdf, which carries distribution-object overhead.
* The normal pdf is written out explicitly for the same reason.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _npdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


class BlackScholesModel:
    """European option pricer. Parameters may be scalars or NumPy arrays."""

    def __init__(self, rate: float, div_yield: float, vol: float):
        self.r = rate
        self.q = div_yield
        self.sigma = vol

    # ---------- core ----------
    def _d1_d2(self, S, K, T):
        vol_sqrt_t = self.sigma * np.sqrt(T)
        d1 = (np.log(S / K) + (self.r - self.q + 0.5 * self.sigma ** 2) * T) / vol_sqrt_t
        return d1, d1 - vol_sqrt_t

    def call_price(self, S, K, T):
        d1, d2 = self._d1_d2(S, K, T)
        return S * np.exp(-self.q * T) * ndtr(d1) - K * np.exp(-self.r * T) * ndtr(d2)

    def put_price(self, S, K, T):
        d1, d2 = self._d1_d2(S, K, T)
        return K * np.exp(-self.r * T) * ndtr(-d2) - S * np.exp(-self.q * T) * ndtr(-d1)

    # ---------- Greeks (Decision 8) ----------
    def call_delta(self, S, K, T):
        d1, _ = self._d1_d2(S, K, T)
        return np.exp(-self.q * T) * ndtr(d1)

    def gamma(self, S, K, T):
        d1, _ = self._d1_d2(S, K, T)
        return np.exp(-self.q * T) * _npdf(d1) / (S * self.sigma * np.sqrt(T))

    def vega(self, S, K, T):
        """Per 1.00 (100 vol points). Divide by 100 for 'per vol point'."""
        d1, _ = self._d1_d2(S, K, T)
        return S * np.exp(-self.q * T) * _npdf(d1) * np.sqrt(T)

    def call_rho(self, S, K, T):
        """Per 1.00 change in r. Multiply by 1e-4 for 'per bp'."""
        _, d2 = self._d1_d2(S, K, T)
        return K * T * np.exp(-self.r * T) * ndtr(d2)

    # ---------- implied vol (used when loading NSE option prices) ----------
    @staticmethod
    def implied_vol(price: float, S: float, K: float, T: float, rate: float,
                    div_yield: float, is_call: bool = True,
                    lo: float = 1e-4, hi: float = 3.0) -> float:
        """Brent root-finder: robust (bracketed) where Newton can diverge for
        deep OTM / near-expiry quotes."""
        def objective(sig: float) -> float:
            m = BlackScholesModel(rate, div_yield, sig)
            model_px = m.call_price(S, K, T) if is_call else m.put_price(S, K, T)
            return float(model_px) - price
        return brentq(objective, lo, hi, xtol=1e-10)
