"""
Project configuration.

All inputs live in immutable dataclasses so that a run is fully reproducible
from one JSON file (see config.example.json). Default values are ILLUSTRATIVE
PLACEHOLDERS - update them from the data sources listed in README.md before
quoting any number.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class MarketParams:
    # 3-year G-sec par yield, semi-annual compounding (source: FBIL / RBI DBIE). Decision 3.
    gsec_yield_3y: float = 0.065
    # Issuer (NBFC) credit spread over G-sec, continuous add-on (source: FBIL/FIMMDA
    # corporate bond valuation matrix, or rated NBFC bond yields). Decision 3 / 14.
    issuer_spread: float = 0.020
    # Implied vol from the longest liquid Nifty option, NOT India VIX (30-day). Decision 5.
    implied_vol: float = 0.16
    # Nifty 50 dividend yield (source: niftyindices.com daily P/E-P/B-DY file).
    dividend_yield: float = 0.013
    # Equity risk premium over the risk-free rate, used only for real-world simulation. Decision 10.
    equity_risk_premium: float = 0.05
    # 3-year bank fixed deposit rate, annual compounding (source: bank websites). Decision 9.
    fd_rate: float = 0.070
    # Nifty ETF total expense ratio (source: AMC factsheet / AMFI).
    etf_expense_ratio: float = 0.0005


@dataclass(frozen=True)
class ProductParams:
    tenor_years: float = 3.0
    issuer_margin: float = 0.02        # upfront structuring margin as fraction of notional
    capital_protection: float = 1.0    # 1.0 = 100% principal protected
    strike_moneyness: float = 1.0      # participation starts at initial Nifty level


@dataclass(frozen=True)
class ClientParams:
    investment: float = 1_000_000.0    # INR 10 lakh
    slab_rate: float = 0.30            # income-tax slab (cess & surcharge ignored, Decision 13)
    ltcg_rate: float = 0.125           # listed equity / equity ETF LTCG
    ltcg_exemption: float = 125_000.0  # annual LTCG exemption


@dataclass(frozen=True)
class CreditParams:
    recovery_rate: float = 0.40        # market-standard senior unsecured assumption


@dataclass(frozen=True)
class SimParams:
    n_paths: int = 200_000
    seed: int = 42
    antithetic: bool = True
    chunk_size: int = 500_000          # streaming chunk for very large path counts (CPU cache / RAM)
    confidence: float = 0.95


@dataclass(frozen=True)
class ProjectConfig:
    market: MarketParams = field(default_factory=MarketParams)
    product: ProductParams = field(default_factory=ProductParams)
    client: ClientParams = field(default_factory=ClientParams)
    credit: CreditParams = field(default_factory=CreditParams)
    sim: SimParams = field(default_factory=SimParams)

    # ---------- (de)serialisation ----------
    @classmethod
    def from_json(cls, path: str | Path) -> "ProjectConfig":
        raw = json.loads(Path(path).read_text())
        return cls(
            market=MarketParams(**raw.get("market", {})),
            product=ProductParams(**raw.get("product", {})),
            client=ClientParams(**raw.get("client", {})),
            credit=CreditParams(**raw.get("credit", {})),
            sim=SimParams(**raw.get("sim", {})),
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    def with_market(self, **kwargs) -> "ProjectConfig":
        """Return a copy with some market inputs overridden (e.g. from live data)."""
        return replace(self, market=replace(self.market, **kwargs))
