"""
Risk metrics on a simulated return distribution (Decision 12).

Primary measure: Expected Shortfall (ES). Also reported: VaR, probability of
loss, mean/median and percentiles. Volatility and Sharpe are deliberately NOT
used as headline numbers - they assume a roughly symmetric distribution and
misread the floored (asymmetric) MLD payoff.

CPU note: quantiles use np.partition (introselect, O(n)) instead of a full
sort (O(n log n)). For 1M paths that is several times faster, and we only
ever need a few order statistics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class RiskReport:
    mean_return: float
    median_return: float
    prob_loss: float
    var: float          # positive number = loss
    es: float           # positive number = loss
    p05: float
    p95: float
    confidence: float

    def as_dict(self) -> dict:
        return asdict(self)


class RiskMetrics:
    def __init__(self, confidence: float = 0.95):
        if not 0.5 < confidence < 1.0:
            raise ValueError("confidence must be in (0.5, 1)")
        self.confidence = confidence

    def value_at_risk(self, returns: np.ndarray) -> float:
        k = int(np.floor((1 - self.confidence) * returns.size))
        return float(-np.partition(returns, k)[k])

    def expected_shortfall(self, returns: np.ndarray) -> float:
        """Average of the worst (1 - confidence) fraction of outcomes."""
        k = max(int(np.floor((1 - self.confidence) * returns.size)), 1)
        worst = np.partition(returns, k)[:k]
        return float(-worst.mean())

    def evaluate(self, returns: np.ndarray) -> RiskReport:
        returns = np.asarray(returns, dtype=float)
        n = returns.size
        a = 1 - self.confidence
        k_lo, k_05, k_mid, k_95 = int(a * n), int(0.05 * n), n // 2, int(0.95 * n)
        # one O(n) partition pass yields every order statistic we need
        part = np.partition(returns, sorted({k_lo, k_05, k_mid, k_95}))
        tail = part[:max(k_lo, 1)]
        return RiskReport(
            mean_return=float(returns.mean()),
            median_return=float(part[k_mid]),
            prob_loss=float(np.count_nonzero(returns < 0) / n),
            var=float(-part[k_lo]),
            es=float(-tail.mean()),
            p05=float(part[k_05]),
            p95=float(part[k_95]),
            confidence=self.confidence,
        )
