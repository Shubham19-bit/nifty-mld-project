"""
Command-line entry point.

Examples
--------
    python main.py                                  # defaults, offline
    python main.py --config config.example.json     # your own inputs
    python main.py --paths 1000000 --live           # bigger run + yfinance context data
    python main.py --yield-csv data/gsec_par_yields.csv \
                   --options-csv data/nifty_options.csv --spot 24500 --valuation-date 2026-12-04
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

# Pin BLAS/OpenMP threads BEFORE numpy is imported. This project is dominated by
# element-wise ufuncs (exp, multiply) that NumPy runs single-threaded anyway;
# extra BLAS threads only add oversubscription overhead on small CPUs.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from dataclasses import replace  # noqa: E402

from mld_advisor.config import ProjectConfig  # noqa: E402
from mld_advisor.pipeline import DataPaths, MLDProjectPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nifty MLD structuring & client suitability")
    p.add_argument("--config", help="JSON config file (see config.example.json)")
    p.add_argument("--paths", type=int, help="Monte Carlo paths (overrides config)")
    p.add_argument("--out", default="output", help="output folder")
    p.add_argument("--live", action="store_true", help="fetch Nifty history / India VIX via yfinance")
    p.add_argument("--nifty-csv", help="niftyindices.com historical CSV")
    p.add_argument("--yield-csv", help="CSV with tenor_years,yield (FBIL / RBI DBIE)")
    p.add_argument("--options-csv", help="Nifty option quotes CSV (NSE bhavcopy)")
    p.add_argument("--spot", type=float, help="Nifty spot on valuation date")
    p.add_argument("--valuation-date", help="YYYY-MM-DD")
    return p.parse_args()


def main() -> None:
    # Windows consoles default to cp1252 and print '±' as garbage; force UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    cfg = ProjectConfig.from_json(args.config) if args.config else ProjectConfig()
    if args.paths:
        cfg = replace(cfg, sim=replace(cfg.sim, n_paths=args.paths))

    pipe = MLDProjectPipeline(cfg, args.out)
    pipe.refresh_market_data(
        DataPaths(args.nifty_csv, args.yield_csv, args.options_csv, args.spot, args.valuation_date),
        use_live=args.live,
    )
    pipe.run()


if __name__ == "__main__":
    main()
