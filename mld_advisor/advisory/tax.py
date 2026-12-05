"""
Indian tax treatment for a resident individual (Decision 13).

Rules modelled (verify against the current Finance Act before use):
* MLD capital gains: taxed at the income slab rate (post-April-2023 regime).
* Equity ETF held > 12 months: LTCG at 12.5% on gains above the annual
  exemption (Rs 1.25 lakh).
* Bank FD interest: taxed at slab rate EVERY YEAR on accrual, which reduces
  the effective compounding rate to r * (1 - slab).

Simplifications (state them): cess and surcharge ignored; capital losses are
not offset against other income; the LTCG exemption is assumed unused by the
client's other holdings and is applied once (all gains realised in one year).
"""
from __future__ import annotations

import numpy as np

from ..config import ClientParams


class IndianTaxEngine:
    def __init__(self, client: ClientParams):
        self.c = client

    def after_tax_mld(self, terminal_value: np.ndarray, invested: float) -> np.ndarray:
        gain = terminal_value - invested
        return terminal_value - self.c.slab_rate * np.maximum(gain, 0.0)

    def after_tax_equity_ltcg(self, terminal_value: np.ndarray, invested: float,
                              exemption: float | None = None) -> np.ndarray:
        ex = self.c.ltcg_exemption if exemption is None else exemption
        gain = terminal_value - invested
        return terminal_value - self.c.ltcg_rate * np.maximum(gain - ex, 0.0)

    def fd_after_tax_value(self, principal: float, rate: float, years: float) -> float:
        return principal * (1.0 + rate * (1.0 - self.c.slab_rate)) ** years

    @staticmethod
    def fd_pre_tax_value(principal: float, rate: float, years: float) -> float:
        return principal * (1.0 + rate) ** years
