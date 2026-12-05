"""
Reporting: console summary, charts (PNG) and an Excel workbook.

Excel output exists because trading and structuring desks consume results
in Excel. Charts use the non-interactive 'Agg'
backend so the project runs headless on any CPU-only machine/server.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..advisory.strategies import StrategyOutcome  # noqa: E402
from ..pricing import StructuringResult  # noqa: E402

_COLORS = ["#1f4e79", "#2e8b57", "#c0504d"]


class ReportWriter:
    def __init__(self, out_dir: str | Path = "output"):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    # ---------- console ----------
    @staticmethod
    def print_structuring(res: StructuringResult, mc: dict) -> None:
        print("\n=== PART A: STRUCTURING ===")
        print(f"Risk-free (cc)          : {res.risk_free_cc:.3%}")
        print(f"Issuer funding (cc)     : {res.issuer_funding_cc:.3%}")
        print(f"Bond leg PV             : {res.bond_pv:.4f}")
        print(f"ATM call PV             : {res.call_pv:.4f}")
        print(f"Participation rate      : {res.participation:.1%}")
        print(f"Note PV (= 1 - margin)  : {res.note_pv:.4f}")
        print(f"Delta  (Rs/100, 1% move): {res.delta_per_1pct:.3f}")
        print(f"Vega   (Rs/100, 1 volpt): {res.vega_per_volpt:.3f}")
        print(f"DV01   (Rs/100, +1bp)   : {res.dv01_bump:.4f}  (analytic {res.dv01_analytic:.4f})")
        print(f"MC check: BS {mc['bs_call']:.5f} | MC {mc['mc_call']:.5f} ± {1.96*mc['mc_std_error']:.5f}"
              f" -> BS inside 95% CI: {mc['bs_inside_ci95']}")

    @staticmethod
    def print_suitability(df: pd.DataFrame, credit: dict, breakeven: float | None) -> None:
        print("\n=== PART B: CLIENT SUITABILITY ===")
        cols = ["strategy", "basis", "mean_return", "median_return", "prob_loss", "var", "es"]
        with pd.option_context("display.float_format", "{:.2%}".format, "display.width", 140):
            print(df[cols].to_string(index=False))
        print(f"\nIssuer PD over tenor (spread-implied): {credit['pd_over_tenor']:.2%}")
        if breakeven is not None:
            print(f"Breakeven participation vs DIY (post-tax mean): {breakeven:.1%}")

    # ---------- charts ----------
    def chart_participation(self, vols, spreads, grid, base_vol, base_spread) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        j = int(np.argmin(np.abs(spreads - base_spread)))
        axes[0].plot(vols * 100, grid[j] * 100, color=_COLORS[0], lw=2)
        axes[0].set(title=f"Participation vs implied vol (spread {spreads[j]:.1%})",
                    xlabel="Implied vol (%)", ylabel="Participation (%)")
        i = int(np.argmin(np.abs(vols - base_vol)))
        axes[1].plot(spreads * 1e4, grid[:, i] * 100, color=_COLORS[1], lw=2)
        axes[1].set(title=f"Participation vs issuer spread (vol {vols[i]:.0%})",
                    xlabel="Issuer spread (bp)", ylabel="Participation (%)")
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.tight_layout()
        path = self.out / "participation_sensitivity.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def chart_convergence(self, conv: list[dict]) -> Path:
        n = np.array([c["n_paths"] for c in conv])
        mc = np.array([c["mc_call"] for c in conv])
        se = np.array([c["mc_std_error"] for c in conv])
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.errorbar(n, mc, yerr=1.96 * se, fmt="o-", color=_COLORS[0], capsize=4, label="Monte Carlo ± 95% CI")
        ax.axhline(conv[0]["bs_call"], color=_COLORS[2], ls="--", label="Black-Scholes")
        ax.set_xscale("log")
        ax.set(title="Monte Carlo convergence to Black-Scholes", xlabel="Paths (log scale)",
               ylabel="ATM call value per unit notional")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = self.out / "mc_convergence.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def chart_distributions(self, outcomes: list[StrategyOutcome], investment: float,
                            slab_rate: float = 0.30) -> Path:
        fig, ax = plt.subplots(figsize=(9, 5))
        bins = np.linspace(-0.7, 1.5, 120)
        for out, col in zip(outcomes, _COLORS):
            r = out.post_tax / investment - 1
            ax.hist(np.clip(r, bins[0], bins[-1]), bins=bins, alpha=0.45, density=True,
                    color=col, label=out.name)
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=f"3-year POST-TAX return distribution ({slab_rate:.0%} slab client)",
               xlabel="Total return over 3 years", ylabel="Density")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = self.out / "post_tax_distributions.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    # ---------- Excel ----------
    def to_excel(self, res: StructuringResult, mc: dict, suit: pd.DataFrame, credit: dict,
                 grid: np.ndarray, vols, spreads, conv: list[dict]) -> Path:
        path = self.out / "mld_analysis.xlsx"
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as xw:
                pd.Series(res.as_dict()).to_frame("value").to_excel(xw, sheet_name="Structuring")
                pd.Series(mc).to_frame("value").to_excel(xw, sheet_name="MC_validation")
                pd.DataFrame(conv).to_excel(xw, sheet_name="MC_convergence", index=False)
                suit.to_excel(xw, sheet_name="Suitability", index=False)
                pd.Series(credit).to_frame("value").to_excel(xw, sheet_name="Credit")
                pd.DataFrame(grid, index=[f"{s:.2%}" for s in spreads],
                             columns=[f"{v:.0%}" for v in vols]).to_excel(xw, sheet_name="Participation_grid")
        except ImportError:  # openpyxl missing -> CSV fallback
            path = self.out / "suitability.csv"
            suit.to_csv(path, index=False)
        return path
