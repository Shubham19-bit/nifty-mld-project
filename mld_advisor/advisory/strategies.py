"""
Client investment alternatives (Decision 9).

    InvestmentStrategy (ABC)
    |-- MLDStrategy            the structured note (with issuer default risk)
    |-- DIYProtectedStrategy   FD 'bond floor' + Nifty ETF with the SAME capital protection
    `-- ETFOnlyStrategy        100% Nifty ETF (unprotected benchmark)

Each strategy maps a ScenarioSet (shared simulated market) to pre-tax and
post-tax terminal values. Every strategy sees the SAME scenarios (common
random numbers), so differences come from the products, not from noise.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..products.instruments import PrincipalProtectedMLD
from .tax import IndianTaxEngine


@dataclass
class ScenarioSet:
    price_growth: np.ndarray         # Nifty 50 price index S_T/S_0 (real-world)
    total_return_growth: np.ndarray  # Nifty 50 TRI growth (dividends reinvested)
    issuer_default: np.ndarray       # bool mask
    horizon: float


@dataclass
class StrategyOutcome:
    name: str
    pre_tax: np.ndarray
    post_tax: np.ndarray


class InvestmentStrategy(ABC):
    name: str = "strategy"

    def __init__(self, investment: float, tax: IndianTaxEngine):
        self.investment = investment
        self.tax = tax

    @abstractmethod
    def terminal_values(self, s: ScenarioSet) -> StrategyOutcome: ...


class MLDStrategy(InvestmentStrategy):
    name = "Nifty MLD"

    def __init__(self, investment: float, tax: IndianTaxEngine,
                 mld: PrincipalProtectedMLD, recovery_rate: float):
        super().__init__(investment, tax)
        self.mld = mld
        self.recovery = recovery_rate

    def terminal_values(self, s: ScenarioSet) -> StrategyOutcome:
        pre = self.investment * self.mld.payoff(s.price_growth)
        # On issuer default the client receives recovery * notional (no upside).
        pre = np.where(s.issuer_default, self.recovery * self.investment, pre)
        post = self.tax.after_tax_mld(pre, self.investment)
        return StrategyOutcome(self.name, pre, post)


class DIYProtectedStrategy(InvestmentStrategy):
    """Put exactly enough in an FD to grow back to the protected amount (pre-tax),
    invest the rest in a Nifty ETF. Same promise as the MLD -> fair comparison."""

    name = "DIY: FD floor + Nifty ETF"

    def __init__(self, investment: float, tax: IndianTaxEngine, fd_rate: float,
                 protection: float, horizon: float, etf_expense_ratio: float):
        super().__init__(investment, tax)
        self.fd_rate = fd_rate
        self.fd_amount = investment * protection / (1.0 + fd_rate) ** horizon
        self.etf_amount = investment - self.fd_amount
        self.expense = etf_expense_ratio

    def terminal_values(self, s: ScenarioSet) -> StrategyOutcome:
        T = s.horizon
        etf_pre = self.etf_amount * s.total_return_growth * np.exp(-self.expense * T)
        fd_pre = self.tax.fd_pre_tax_value(self.fd_amount, self.fd_rate, T)
        fd_post = self.tax.fd_after_tax_value(self.fd_amount, self.fd_rate, T)
        etf_post = self.tax.after_tax_equity_ltcg(etf_pre, self.etf_amount)
        return StrategyOutcome(self.name, etf_pre + fd_pre, etf_post + fd_post)


class ETFOnlyStrategy(InvestmentStrategy):
    name = "100% Nifty ETF"

    def __init__(self, investment: float, tax: IndianTaxEngine, etf_expense_ratio: float):
        super().__init__(investment, tax)
        self.expense = etf_expense_ratio

    def terminal_values(self, s: ScenarioSet) -> StrategyOutcome:
        pre = self.investment * s.total_return_growth * np.exp(-self.expense * s.horizon)
        post = self.tax.after_tax_equity_ltcg(pre, self.investment)
        return StrategyOutcome(self.name, pre, post)
