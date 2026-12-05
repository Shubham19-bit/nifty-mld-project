"""
Terminal-value GBM simulator (Decisions 6 and 11).

Why terminal-only?  The MLD payoff depends only on S_T, and under GBM S_T has
an exact closed-form distribution:

    S_T / S_0 = exp((mu - 0.5 sigma^2) T + sigma sqrt(T) Z),   Z ~ N(0, 1)

so ONE draw per path gives the exact distribution - no time-stepping and no
discretisation error. That is ~750x less work than daily steps over 3 years.

CPU optimisations
-----------------
1. Common random numbers (CRN): the standard normals Z are drawn ONCE and
   reused for the risk-neutral (pricing) and real-world (client) scenarios.
   Only the drift changes, so a second scenario costs one exp() pass instead
   of a fresh RNG pass - and differences between scenarios are not polluted
   by sampling noise.
2. Antithetic variates: draw n/2 normals, mirror them. Halves RNG cost and
   reduces variance for monotone payoffs like a call.
3. PCG64 generator (numpy default_rng) - faster and statistically better than
   the legacy Mersenne Twister np.random.* API.
4. In-place ufuncs (out=...) avoid allocating temporaries on the hot path.
5. Streaming estimator for huge path counts: chunks of `chunk_size` keep the
   working set in RAM/cache and accumulate only running sums (O(1) memory).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class MCEstimate:
    price: float
    std_error: float
    n_paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


class GBMTerminalSimulator:
    def __init__(self, vol: float, maturity: float, n_paths: int, seed: int = 42,
                 antithetic: bool = True, chunk_size: int = 500_000,
                 dtype: type = np.float64):
        self.sigma = vol
        self.T = maturity
        self.n_paths = int(n_paths)
        self.seed = seed
        self.antithetic = antithetic
        self.chunk_size = int(chunk_size)
        self.dtype = dtype
        self._rng = np.random.default_rng(seed)
        self._z: np.ndarray | None = None

    # ---------- random numbers ----------
    def _draw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if self.antithetic:
            half = rng.standard_normal((n + 1) // 2, dtype=self.dtype)
            return np.concatenate((half, -half))[:n]
        return rng.standard_normal(n, dtype=self.dtype)

    @property
    def normals(self) -> np.ndarray:
        """Shared standard normals (lazily drawn once) - the CRN backbone."""
        if self._z is None:
            self._z = self._draw(self.n_paths, self._rng)
        return self._z

    # ---------- scenario generation ----------
    def growth(self, drift: float) -> np.ndarray:
        """S_T/S_0 for every path under the given drift, reusing shared normals."""
        out = np.multiply(self.normals, self.sigma * np.sqrt(self.T))
        out += (drift - 0.5 * self.sigma ** 2) * self.T
        np.exp(out, out=out)
        return out

    def risk_neutral_growth(self, rate: float, div_yield: float) -> np.ndarray:
        """Pricing measure (Decision 10): price index drifts at r - q."""
        return self.growth(rate - div_yield)

    def real_world_price_growth(self, expected_total_return: float, div_yield: float) -> np.ndarray:
        """Client measure: price index drifts at mu - q (dividends not included)."""
        return self.growth(expected_total_return - div_yield)

    def real_world_total_return_growth(self, expected_total_return: float) -> np.ndarray:
        """Client measure for an ETF that reinvests dividends: drift mu."""
        return self.growth(expected_total_return)

    # ---------- streaming MC estimator (validation / convergence) ----------
    def streaming_price(self, payoff: Callable[[np.ndarray], np.ndarray], drift: float,
                        discount_factor: float, n_paths: int | None = None,
                        seed: int | None = None) -> MCEstimate:
        """O(1)-memory Monte Carlo price using chunked generation."""
        n_total = int(n_paths or self.n_paths)
        rng = np.random.default_rng(self.seed if seed is None else seed)
        vol_sqrt_t = self.sigma * np.sqrt(self.T)
        mu_t = (drift - 0.5 * self.sigma ** 2) * self.T
        chunk = self.chunk_size - (self.chunk_size % 2)   # even chunks keep antithetic pairs intact
        s1 = s2 = 0.0
        done = k = 0
        while done < n_total:
            n = min(chunk, n_total - done)
            z = self._draw(n, rng)
            z *= vol_sqrt_t
            z += mu_t
            np.exp(z, out=z)
            pv = payoff(z) * discount_factor
            if self.antithetic and n > 1:
                # average each antithetic pair -> independent samples -> honest std error
                h = n // 2
                pv = 0.5 * (pv[:h] + pv[h:2 * h])
            s1 += float(pv.sum())
            s2 += float(np.dot(pv, pv))
            k += pv.size
            done += n
        mean = s1 / k
        var = max(s2 / k - mean * mean, 0.0)
        return MCEstimate(mean, np.sqrt(var / k), n_total)
