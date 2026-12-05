"""
Market data loaders.

Every loader follows the same contract:
    * try the live / file source,
    * on ANY failure fall back to the config value and say so (never crash a run).

Sources (details and URLs in README.md, section 'Data sources'):
    NiftyHistoryLoader  - Nifty 50 history: yfinance '^NSEI' or a CSV downloaded
                          from niftyindices.com
    IndiaVixLoader      - India VIX via yfinance '^INDIAVIX' (context ONLY - it is a
                          30-day measure, never used as the 3-year pricing vol)
    YieldCurveLoader    - FBIL / RBI DBIE G-sec par yields exported to CSV
    OptionChainLoader   - NSE F&O bhavcopy CSV -> implied vol of the longest liquid option
    AMFINavLoader       - mutual fund / ETF NAV history from mfapi.in (AMFI data)

Optional dependencies (yfinance, requests) are imported lazily so the core
project runs with only numpy / scipy / pandas / matplotlib.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.black_scholes import BlackScholesModel

log = logging.getLogger(__name__)
TRADING_DAYS = 252


@dataclass
class LoadResult:
    value: float
    source: str


# ---------------------------------------------------------------------------
class NiftyHistoryLoader:
    """Daily Nifty 50 closes -> historical vol (sanity check for implied vol)."""

    def __init__(self, csv_path: str | Path | None = None, ticker: str = "^NSEI",
                 start: str = "2010-01-01"):
        self.csv_path = Path(csv_path) if csv_path else None
        self.ticker = ticker
        self.start = start

    def load_prices(self) -> pd.Series:
        if self.csv_path and self.csv_path.exists():
            # niftyindices.com export columns: Date, Open, High, Low, Close
            df = pd.read_csv(self.csv_path)
            date_col = next(c for c in df.columns if c.strip().lower() == "date")
            close_col = next(c for c in df.columns if c.strip().lower() == "close")
            s = pd.Series(df[close_col].values, index=pd.to_datetime(df[date_col], dayfirst=True))
            return s.sort_index().astype(float)
        import yfinance as yf  # optional dependency
        data = yf.download(self.ticker, start=self.start, progress=False, auto_adjust=False)
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        return close.dropna().astype(float)

    @staticmethod
    def historical_vol(prices: pd.Series, window_years: float | None = None) -> float:
        logret = np.diff(np.log(prices.to_numpy()))
        if window_years:
            logret = logret[-int(window_years * TRADING_DAYS):]
        return float(logret.std(ddof=1) * np.sqrt(TRADING_DAYS))

    def long_run_vol(self, fallback: float) -> LoadResult:
        try:
            prices = self.load_prices()
            return LoadResult(self.historical_vol(prices), f"historical ({len(prices)} days)")
        except Exception as exc:  # network down, no yfinance, bad CSV ...
            log.warning("Nifty history unavailable (%s) - using config value", exc)
            return LoadResult(fallback, "config fallback")


# ---------------------------------------------------------------------------
class IndiaVixLoader:
    def __init__(self, ticker: str = "^INDIAVIX"):
        self.ticker = ticker

    def latest(self) -> LoadResult | None:
        try:
            import yfinance as yf
            s = yf.download(self.ticker, period="1mo", progress=False)["Close"].dropna()
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            return LoadResult(float(s.iloc[-1]) / 100.0, "yfinance ^INDIAVIX (30-day, context only)")
        except Exception as exc:
            log.warning("India VIX unavailable (%s)", exc)
            return None


# ---------------------------------------------------------------------------
class YieldCurveLoader:
    """Reads a CSV with columns: tenor_years, yield  (yield in % or decimal).

    Build it from FBIL 'G-Sec Par Yield' daily publication or RBI DBIE.
    """

    def __init__(self, csv_path: str | Path | None):
        self.csv_path = Path(csv_path) if csv_path else None

    def yield_at(self, tenor: float, fallback: float) -> LoadResult:
        try:
            df = pd.read_csv(self.csv_path)
            y = df["yield"].astype(float).to_numpy()
            y = np.where(y > 1, y / 100.0, y)  # accept 6.5 or 0.065
            val = float(np.interp(tenor, df["tenor_years"].astype(float).to_numpy(), y))
            return LoadResult(val, f"CSV {self.csv_path.name} (linear interp at {tenor}y)")
        except Exception as exc:
            log.warning("Yield CSV unavailable (%s) - using config value", exc)
            return LoadResult(fallback, "config fallback")


# ---------------------------------------------------------------------------
class OptionChainLoader:
    """Implied vol from an NSE F&O bhavcopy (or any CSV) of Nifty option quotes.

    Expected columns: expiry (date), strike, option_type (CE/PE), close, open_interest.
    Selects the LONGEST expiry that still has open interest above `min_oi`, then
    the strike closest to spot, and backs out the Black-Scholes implied vol.
    """

    def __init__(self, csv_path: str | Path | None, min_oi: float = 1_000):
        self.csv_path = Path(csv_path) if csv_path else None
        self.min_oi = min_oi

    def implied_vol(self, spot: float, valuation_date: str, rate: float, div_yield: float,
                    fallback: float) -> LoadResult:
        try:
            df = pd.read_csv(self.csv_path, parse_dates=["expiry"])
            df = df[(df["option_type"] == "CE") & (df["open_interest"] >= self.min_oi)]
            expiry = df["expiry"].max()
            row = df[df["expiry"] == expiry].iloc[(df[df["expiry"] == expiry]["strike"] - spot).abs().argsort()[:1]]
            T = (expiry - pd.Timestamp(valuation_date)).days / 365.0
            iv = BlackScholesModel.implied_vol(float(row["close"].iloc[0]), spot,
                                               float(row["strike"].iloc[0]), T, rate, div_yield)
            return LoadResult(iv, f"NSE option {expiry.date()} K={row['strike'].iloc[0]} (T={T:.2f}y)")
        except Exception as exc:
            log.warning("Option data unavailable (%s) - using config value", exc)
            return LoadResult(fallback, "config fallback")


# ---------------------------------------------------------------------------
class AMFINavLoader:
    """NAV history for any Indian mutual fund / ETF scheme via mfapi.in (AMFI data).

    Find scheme codes at https://www.amfiindia.com or https://api.mfapi.in/mf/search?q=nifty
    """

    BASE = "https://api.mfapi.in/mf/{code}"

    def nav_history(self, scheme_code: int) -> pd.Series | None:
        try:
            import requests
            js = requests.get(self.BASE.format(code=scheme_code), timeout=15).json()
            df = pd.DataFrame(js["data"])
            s = pd.Series(df["nav"].astype(float).values,
                          index=pd.to_datetime(df["date"], format="%d-%m-%Y"))
            return s.sort_index()
        except Exception as exc:
            log.warning("AMFI NAV unavailable (%s)", exc)
            return None
