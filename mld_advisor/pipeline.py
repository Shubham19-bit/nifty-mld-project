"""
Orchestrator: wires the modules together (facade pattern).

    config -> [data loaders] -> Structurer (Part A) -> SuitabilityAnalyzer (Part B) -> ReportWriter
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from .advisory.suitability import SuitabilityAnalyzer
from .config import ProjectConfig
from .data.loaders import IndiaVixLoader, NiftyHistoryLoader, OptionChainLoader, YieldCurveLoader
from .pricing import Structurer
from .reporting.report import ReportWriter
from .simulation.gbm import GBMTerminalSimulator

log = logging.getLogger(__name__)


@dataclass
class DataPaths:
    nifty_csv: str | None = None
    yield_csv: str | None = None
    options_csv: str | None = None
    spot: float | None = None
    valuation_date: str | None = None


class MLDProjectPipeline:
    def __init__(self, cfg: ProjectConfig, out_dir: str = "output"):
        self.cfg = cfg
        self.writer = ReportWriter(out_dir)
        self.data_log: dict[str, str] = {}

    # ---------- optional live/file data ----------
    def refresh_market_data(self, paths: DataPaths, use_live: bool = False) -> None:
        m = self.cfg.market
        updates = {}
        if paths.yield_csv:
            r = YieldCurveLoader(paths.yield_csv).yield_at(self.cfg.product.tenor_years, m.gsec_yield_3y)
            updates["gsec_yield_3y"] = r.value
            self.data_log["gsec_yield_3y"] = r.source
        if paths.options_csv and paths.spot and paths.valuation_date:
            rf = 2 * np.log1p(updates.get("gsec_yield_3y", m.gsec_yield_3y) / 2)
            r = OptionChainLoader(paths.options_csv).implied_vol(
                paths.spot, paths.valuation_date, rf, m.dividend_yield, m.implied_vol)
            updates["implied_vol"] = r.value
            self.data_log["implied_vol"] = r.source
        if use_live or paths.nifty_csv:
            hv = NiftyHistoryLoader(paths.nifty_csv).long_run_vol(m.implied_vol)
            self.data_log["historical_vol_check"] = f"{hv.value:.2%} ({hv.source})"
            vix = IndiaVixLoader().latest() if use_live else None
            if vix:
                self.data_log["india_vix_context"] = f"{vix.value:.2%} ({vix.source})"
        if updates:
            self.cfg = self.cfg.with_market(**updates)

    # ---------- main run ----------
    def run(self) -> dict:
        t0 = time.perf_counter()
        cfg = self.cfg

        # Part A
        structurer = Structurer(cfg)
        note, res = structurer.run()
        sim = GBMTerminalSimulator(cfg.market.implied_vol, cfg.product.tenor_years, cfg.sim.n_paths,
                                   cfg.sim.seed, cfg.sim.antithetic, cfg.sim.chunk_size)
        mc = structurer.validate_with_mc(sim, note)
        conv = structurer.convergence_study(sim, note)
        vols = np.linspace(0.10, 0.30, 41)
        spreads = np.linspace(0.0, 0.04, 41)
        grid = structurer.participation_grid(vols, spreads)

        # Part B
        analyzer = SuitabilityAnalyzer(cfg, note, sim)
        suit_df, outcomes = analyzer.run()
        credit = analyzer.credit_summary()
        breakeven = analyzer.breakeven_participation()

        t_compute = time.perf_counter() - t0

        # Reporting
        self.writer.print_structuring(res, mc)
        self.writer.print_suitability(suit_df, credit, breakeven)
        files = [
            self.writer.chart_participation(vols, spreads, grid, cfg.market.implied_vol, cfg.market.issuer_spread),
            self.writer.chart_convergence(conv),
            self.writer.chart_distributions(outcomes, cfg.client.investment, cfg.client.slab_rate),
            self.writer.to_excel(res, mc, suit_df, credit, grid, vols, spreads, conv),
        ]
        if self.data_log:
            print("\nData sources used:")
            for k, v in self.data_log.items():
                print(f"  {k:<22}: {v}")
        elapsed = time.perf_counter() - t0
        print(f"\nOutputs: {', '.join(str(f) for f in files)}")
        print(f"Runtime: {elapsed:.2f}s total = {t_compute:.2f}s compute "
              f"({cfg.sim.n_paths:,} paths + 2M-path convergence) + "
              f"{elapsed - t_compute:.2f}s charts/Excel")
        return {"structuring": res, "mc": mc, "suitability": suit_df, "credit": credit,
                "breakeven_participation": breakeven, "files": files, "runtime_s": elapsed, "compute_s": t_compute}
