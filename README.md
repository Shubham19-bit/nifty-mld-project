# Nifty-Linked MLD: Structuring & Client Suitability Engine

> **One product, two desks.**
> **Part A (Structuring):** design and price a 3-year principal-protected Nifty 50 Market-Linked Debenture (MLD) and solve for the participation rate the issuer can offer.
> **Part B (Wealth / IPAS):** decide whether a 30%-tax-bracket Indian HNI should actually buy it, compared with a do-it-yourself alternative, on an after-tax, tail-risk and credit-risk basis.

Python · NumPy · SciPy · pandas · Matplotlib · Excel output · object-oriented · CPU-optimised (all pricing + simulation, incl. a 2M-path convergence study, in ~0.5 s of compute on a laptop CPU)

---

## Table of contents
1. [The question this project answers](#1-the-question-this-project-answers)
2. [Quick start](#2-quick-start)
3. [Project structure & OOP design](#3-project-structure--oop-design)
4. [Data sources & external APIs](#4-data-sources--external-apis)
5. [Configuration reference](#5-configuration-reference)
6. [Design decisions (what, why, why not the alternatives)](#6-design-decisions)
7. [CPU optimisation](#7-cpu-optimisation)
8. [Outputs & how to read them](#8-outputs--how-to-read-them)
9. [Sample results](#9-sample-results-placeholder-inputs)
10. [Validation & tests](#10-validation--tests)
11. [Limitations (and which way each one biases the result)](#11-limitations)
12. [Future work](#12-future-work)
13. [Glossary](#13-glossary-for-beginners)
14. [Disclaimer](#14-disclaimer)

---

## 1. The question this project answers

> *"What participation rate can an NBFC issuer offer on a 3-year, 100% principal-protected Nifty 50 MLD after a 2% structuring margin, and is that note actually better, after tax and after credit risk, for a 30%-slab client than putting the same money into an FD + Nifty ETF combination that gives the same capital protection?"*

**Product payoff at maturity (per ₹100 invested):**

```
Payoff = 100 + Participation × 100 × max(Nifty_T / Nifty_0 − 1, 0)     (if the issuer survives)
Payoff = Recovery × 100                                                (if the issuer defaults)
```

**Key idea:** the MLD is exactly **a zero-coupon bond + a call option on the Nifty**. The issuer uses ~78% of your money to "buy back" the principal (the bond), keeps a margin, and spends the rest on Nifty call options. The number of calls it can afford is the participation rate.

---

## 2. Quick start

```bash
git clone <your-repo-url> && cd nifty-mld-project
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py                                         # runs fully offline on placeholder inputs
python -m pytest -q                                    # 10 sanity tests
```

### Command-line options

| Flag | Meaning |
|---|---|
| `--config config.example.json` | Load all inputs from JSON (edit this file with real market data) |
| `--paths 1000000` | Monte Carlo path count (default 200,000) |
| `--out output` | Output folder |
| `--live` | Fetch Nifty history and India VIX through `yfinance` (sanity checks only) |
| `--nifty-csv data/nifty50.csv` | Historical Nifty CSV from niftyindices.com |
| `--yield-csv data/gsec_par_yields.csv` | G-sec par yields (`tenor_years,yield`) from FBIL / RBI DBIE |
| `--options-csv data/nifty_options.csv --spot 24500 --valuation-date 2026-12-04` | Nifty option quotes → implied vol of the longest liquid option |

Every data loader **falls back to the config value** if a source is unavailable, so a run never crashes because a website is down.

---

## 3. Project structure & OOP design

```
nifty-mld-project/
├── main.py                       # CLI entry point (pins BLAS threads, parses args)
├── config.example.json           # all inputs in one reproducible file
├── requirements.txt
├── mld_advisor/
│   ├── config.py                 # frozen dataclasses: Market/Product/Client/Credit/Sim params
│   ├── pipeline.py               # MLDProjectPipeline: facade that wires everything together
│   ├── pricing.py                # Structurer + StructuringResult            (PART A)
│   ├── models/
│   │   ├── curves.py             # FlatCurve, CreditAdjustedCurve
│   │   └── black_scholes.py      # BlackScholesModel (vectorised price, Greeks, implied vol)
│   ├── products/
│   │   └── instruments.py        # Instrument ABC → ZeroCouponBond, EuropeanCall, PrincipalProtectedMLD
│   ├── simulation/
│   │   └── gbm.py                # GBMTerminalSimulator (CRN, antithetic, streaming), MCEstimate
│   ├── risk/
│   │   ├── metrics.py            # RiskMetrics → RiskReport (VaR, ES, P(loss) …)
│   │   └── credit.py             # ReducedFormCreditModel (hazard rate from spread)
│   ├── advisory/                 #                                            (PART B)
│   │   ├── tax.py                # IndianTaxEngine
│   │   ├── strategies.py         # InvestmentStrategy ABC → MLD / DIY / ETF strategies
│   │   └── suitability.py        # SuitabilityAnalyzer
│   ├── data/
│   │   └── loaders.py            # Nifty, India VIX, yield curve, option chain, AMFI NAV loaders
│   └── reporting/
│       └── report.py             # ReportWriter: console, PNG charts, Excel workbook
├── tests/test_core.py
├── data/                         # put downloaded CSVs here
└── output/                       # generated charts + mld_analysis.xlsx
```

### Class diagram

```mermaid
classDiagram
    class Instrument {<<abstract>> +payoff(growth) +present_value()}
    Instrument <|-- ZeroCouponBond
    Instrument <|-- EuropeanCall
    Instrument <|-- PrincipalProtectedMLD
    PrincipalProtectedMLD *-- ZeroCouponBond
    PrincipalProtectedMLD *-- EuropeanCall
    EuropeanCall --> BlackScholesModel
    ZeroCouponBond --> FlatCurve
    FlatCurve <|-- CreditAdjustedCurve

    class InvestmentStrategy {<<abstract>> +terminal_values(ScenarioSet)}
    InvestmentStrategy <|-- MLDStrategy
    InvestmentStrategy <|-- DIYProtectedStrategy
    InvestmentStrategy <|-- ETFOnlyStrategy
    MLDStrategy --> PrincipalProtectedMLD
    InvestmentStrategy --> IndianTaxEngine

    Structurer --> PrincipalProtectedMLD
    Structurer --> GBMTerminalSimulator
    SuitabilityAnalyzer --> GBMTerminalSimulator
    SuitabilityAnalyzer --> ReducedFormCreditModel
    SuitabilityAnalyzer --> RiskMetrics
    SuitabilityAnalyzer --> InvestmentStrategy
    MLDProjectPipeline --> Structurer
    MLDProjectPipeline --> SuitabilityAnalyzer
    MLDProjectPipeline --> ReportWriter
```

### OOP principles used, and why

| Principle | Where | Why it helps here |
|---|---|---|
| **Abstraction** | `Instrument`, `InvestmentStrategy` (ABCs) | Any new product (autocallable, reverse convertible) or new client alternative (CPPI) plugs in by implementing `payoff()` / `terminal_values()`. Nothing else changes. |
| **Composition over inheritance** | `PrincipalProtectedMLD` *has-a* `ZeroCouponBond` and *has-a* `EuropeanCall` | Mirrors the financial decomposition exactly. An MLD *is not a kind of* bond; it *contains* one. |
| **Inheritance (where it is genuinely "is-a")** | `CreditAdjustedCurve(FlatCurve)` | An issuer curve *is* a flat curve with a spread added; it reuses `discount_factor()` and `shifted()`. |
| **Encapsulation** | `GBMTerminalSimulator` hides its RNG and cached normals | Callers ask for `risk_neutral_growth()` or `real_world_price_growth()`. They cannot accidentally reseed or desynchronise scenarios. |
| **Single responsibility** | Tax, credit, risk metrics, reporting are separate classes | Each can be tested and swapped independently (e.g. a new Finance Act only touches `IndianTaxEngine`). |
| **Immutability** | `@dataclass(frozen=True)` configs and results | A run is reproducible from one JSON file; no function can silently mutate inputs. |
| **Facade** | `MLDProjectPipeline` | One call (`run()`) orchestrates loaders → pricing → advisory → reporting. |
| **Dependency injection** | Simulator passed into `Structurer` and `SuitabilityAnalyzer` | Both parts share the same scenarios (common random numbers), and tests can inject small simulators. |

---

## 4. Data sources & external APIs

> All defaults in `config.py` are **illustrative placeholders**. Replace them with values on your valuation date before quoting any result. The project runs offline; live sources are optional.

| Input | Used for | Primary source | How to get it | Access |
|---|---|---|---|---|
| **3-year G-sec par yield** | Risk-free rate (Decisions 3, 10) | **FBIL**: G-Sec par yield curve, daily (`fbil.org.in`) | Download the daily par-yield table, save as CSV with columns `tenor_years,yield`, pass via `--yield-csv` | Free, manual download |
| | | **RBI DBIE** (`dbie.rbi.org.in`): Financial Markets → Government securities | Same CSV format | Free, manual |
| | | **CCIL** (`ccilindia.com`): G-sec market data / yield curve | Cross-check | Free, manual |
| **Issuer (NBFC) credit spread** | Bond-leg discounting and default probability (Decisions 3, 14) | Yields of listed NBFC bonds of the issuer's rating (NSE/BSE debt segment, issuer offer documents, rating-agency reports from CRISIL / ICRA / CARE) minus the G-sec yield of the same tenor | Compute `spread = NBFC bond yield − G-sec yield`, set `issuer_spread` in config | Free, manual |
| **Nifty implied volatility** | Option pricing (Decision 5) | **NSE F&O bhavcopy** (`nseindia.com` → All Reports → Derivatives): daily close, strike, expiry, open interest for every Nifty option | Save Nifty rows as CSV with `expiry,strike,option_type,close,open_interest`; pass with `--options-csv --spot --valuation-date`. The loader picks the longest expiry with real open interest, takes the near-ATM call and backs out implied vol (Brent solver) | Free, **manual download**. NSE restricts automated scraping; respect its terms of use |
| **India VIX** | Context only (never used as the 3-year vol; see Decision 5) | `yfinance` ticker `^INDIAVIX`; NSE India VIX page | `--live` | Free, unofficial API |
| **Nifty 50 history** | Historical-vol sanity check (Decision 5) | **niftyindices.com** → Reports → Historical Data (index values) | Save CSV (`Date,Open,High,Low,Close`), pass with `--nifty-csv` | Free, manual |
| | | `yfinance` ticker `^NSEI` | `--live` | Free, unofficial API |
| **Nifty 50 dividend yield** | Black-Scholes `q`, MLD forgoes dividends (Decisions 4, 9) | **niftyindices.com** → Historical Data → P/E, P/B & Div Yield | Read the latest `Div Yield`, set `dividend_yield` | Free, manual |
| **Fixed deposit rate (3-year)** | DIY bond floor (Decision 9) | Large bank websites (e.g. SBI, HDFC Bank) term-deposit rate cards | Set `fd_rate` | Free, manual |
| **Nifty ETF expense ratio / NAV** | DIY & ETF strategies (Decision 9) | **AMFI** (`amfiindia.com`), daily NAV file `https://www.amfiindia.com/spages/NAVAll.txt`; scheme factsheets for expense ratio | Set `etf_expense_ratio` | Free |
| | | **mfapi.in**: JSON NAV history `https://api.mfapi.in/mf/{scheme_code}` (search: `https://api.mfapi.in/mf/search?q=nifty`) | `AMFINavLoader().nav_history(code)` | Free, community API built on AMFI data |
| **Tax rates** | After-tax comparison (Decision 13) | Income Tax Department (`incometaxindia.gov.in`), current Finance Act | Update `slab_rate`, `ltcg_rate`, `ltcg_exemption` | Free |
| **Equity risk premium** | Real-world simulation (Decision 10) | Your assumption; cross-check against published India ERP estimates (e.g. Damodaran's country risk premium data) | Set `equity_risk_premium`; the README results show it is a key driver | Assumption |

**Reliability notes**
* `yfinance` and `mfapi.in` are **unofficial / community** APIs: convenient, but they can change or break without notice. That's why the loaders are optional and always fall back to config values.
* Treat official publications (FBIL, RBI, NSE, AMFI, niftyindices) as the source of truth, and cite them when presenting numbers.

---

## 5. Configuration reference

`config.example.json` (generated from the defaults):

| Section | Field | Default | Meaning |
|---|---|---|---|
| market | `gsec_yield_3y` | 0.065 | 3y G-sec par yield (semi-annual compounding) |
| | `issuer_spread` | 0.020 | NBFC spread over G-sec |
| | `implied_vol` | 0.16 | 3y Nifty implied vol |
| | `dividend_yield` | 0.013 | Nifty dividend yield |
| | `equity_risk_premium` | 0.05 | Expected excess return of the Nifty (real-world only) |
| | `fd_rate` | 0.07 | 3y FD rate (annual compounding) |
| | `etf_expense_ratio` | 0.0005 | Nifty ETF TER |
| product | `tenor_years` | 3 | Note maturity |
| | `issuer_margin` | 0.02 | Upfront structuring margin |
| | `capital_protection` | 1.0 | 100% principal protection |
| | `strike_moneyness` | 1.0 | Participation starts at the initial level (ATM) |
| client | `investment` | 1,000,000 | ₹10 lakh |
| | `slab_rate` | 0.30 | Income-tax slab |
| | `ltcg_rate` / `ltcg_exemption` | 0.125 / 125,000 | Equity LTCG |
| credit | `recovery_rate` | 0.40 | Recovery on issuer default |
| sim | `n_paths` / `seed` / `antithetic` / `chunk_size` / `confidence` | 200,000 / 42 / true / 500,000 / 0.95 | Monte Carlo settings |

---

## 6. Design decisions

Each decision lists **what was chosen, why, what was rejected and why**, plus a one-line answer for interviews.

### Part A: Structuring

#### Decision 1: Product: 3-year principal-protected Nifty MLD
| Alternative | Why rejected |
|---|---|
| Plain Nifty option | Not a structured product; nothing to structure. |
| Barrier option | Common student project; not what Indian HNIs actually buy. |
| Autocallable | Path-dependent and skew-sensitive, so it needs Heston and path simulation. Planned as future work. |
| Reverse convertible | Client *sells* a put, so capital isn't protected; harder suitability story. |

**Why chosen:** it's the dominant Indian retail/HNI structured product, and it decomposes **exactly** into bond + call, so every assumption can be made explicit.
> *"I picked the simplest real structured product that decomposes exactly, so I could get every assumption right instead of approximating a harder one."*

#### Decision 2: Pricing method: static replication (bond + call)
| Alternative | Why rejected |
|---|---|
| Monte Carlo on the whole note | Adds sampling noise where an exact answer exists. |
| PDE / finite differences | Overkill for a payoff that depends only on the terminal level. |

**Why chosen:** the payoff is European (no barriers, no early redemption), so decomposition is exact and mirrors how the desk physically hedges it: buy/fund the bond, buy the option.
> *"The payoff is European, so pricing the bond and option separately is exact; simulation would only add noise."*

#### Decision 3: Discounting: 3y G-sec + issuer spread on the bond leg only
| Alternative | Why rejected |
|---|---|
| G-sec only | Treats an NBFC as risk-free (IL&FS 2018 showed otherwise). |
| FD rate | A retail product rate, not a market valuation rate. |
| RBI repo rate | Overnight rate; wrong tenor. |
| Bootstrapped full curve | Unnecessary: the bond has **one cash flow at 3y**, so only the 3y point matters. A full curve matters for multi-cash-flow instruments. |

**Compounding convention:** G-sec yields are semi-annual; converted to continuous (`r = 2·ln(1 + y/2)`) so discounting, Black-Scholes and GBM share one convention.
**Why the spread is applied to the bond leg only:** the issuer buys the option hedge at market (risk-free) prices, while its own funding level determines how cheaply it can fund the protected principal. This is the issuer's **funding benefit**.
> *"One cash flow means I only need the 3-year point; I discount at the issuer's funding level because that's what funds the option budget."*

#### Decision 4: Option model: Black-Scholes-Merton with dividend yield
| Alternative | Why rejected |
|---|---|
| Binomial tree | Converges to Black-Scholes for European options; its advantage (early exercise) isn't needed. |
| Monte Carlo as primary | Same answer, slower and noisy; used as a **validator** instead (Decision 6). |
| Heston / local vol | They exist to capture **skew**, which matters most for OTM options (e.g. a 60% knock-in put). This option is **ATM**, where skew matters least. |
| Bachelier (normal) | Built for quantities that can go negative (rates, spreads); an equity index cannot. |

**Why chosen:** exact for European payoffs; the market quotes options in Black-Scholes implied vol, so inputs and model are consistent.
> *"Black-Scholes is exact for a European payoff, and its main weakness, no skew, matters least at the money."*

#### Decision 5: Volatility input: implied vol of the longest liquid Nifty option, checked against historical vol
| Alternative | Why rejected |
|---|---|
| **India VIX** | A **30-day** volatility measure. Using it for a 3-year option is a tenor mismatch: in a calm month it under-prices the option. |
| Historical vol only | Backward-looking; not the price at which the option can actually be bought. |
| GARCH forecast | Useful for short horizons; over 3 years it mean-reverts to the long-run level anyway. |

**Why chosen:** price at the market's cost of volatility; long-dated Nifty options trade thinly, so cross-check against long-run historical vol and **show the full sensitivity chart** instead of trusting one number.
> *"Vol must match the option's tenor; VIX is 30-day, so I used long-dated implied vol and showed the sensitivity."*

#### Decision 6: Validation: terminal-value Monte Carlo, 100k-2M paths, with a confidence interval
| Alternative | Why rejected |
|---|---|
| Binomial tree as validator | Works, but can't be reused for Part B; Monte Carlo serves both parts. |
| Daily time-stepping | Unnecessary: under GBM the terminal level has an exact distribution, so one draw per path is exact (no discretisation error) and ~750× less work. Daily steps are only needed for barriers. |
| 10k paths | Too noisy (standard error ∝ 1/√N). |
| 10M+ paths by default | Diminishing returns; available via `--paths` and the streaming estimator. |

> *"I simulate the terminal value directly because the payoff only depends on it, and report a confidence interval to prove Monte Carlo agrees with Black-Scholes."*

#### Decision 7: Participation solver: closed form
`participation = (1 − margin − PV_bond) / PV_call`

| Alternative | Why rejected |
|---|---|
| Numerical root-finding (bisection, Newton, Brent) | Only needed when value is non-linear in the unknown. Note value is **linear** in participation. A root-finder becomes necessary for autocallable coupons. |

> *"Value is linear in participation, so I solve it directly; I'd use a root-finder for non-linear terms like autocall coupons."*

#### Decision 8: Risk sensitivities: delta, vega and DV01 (gamma reported)
| Alternative | Why not the focus |
|---|---|
| Gamma as a headline | Small for a 3y ATM option; reported but secondary. |
| Theta | Deterministic decay here; not where desk risk sits. |
| Option Greeks only, ignoring rates | **Common miss:** the 3-year bond is ~78% of the note, so rate risk (DV01) is material. |

**Method:** analytic Black-Scholes Greeks, plus a **bump-and-revalue DV01** cross-checked against the analytic value (a test enforces agreement).
> *"Most of the note is a bond, so rate risk matters as much as delta and vega."*

### Part B: Wealth advisory / IPAS

#### Decision 9: Comparison set: MLD vs DIY same-protection vs 100% ETF
| Alternative | Why rejected |
|---|---|
| Arbitrary 70/30 FD + ETF | Doesn't promise the same protection, so it's not a fair comparison. |
| CPPI (dynamic protection) | Needs path simulation and rebalancing rules; future work. |
| ETF only | Unfair to the MLD (different protection). |

**DIY construction:** put exactly `Investment / (1 + FD rate)^T` in a 3-year FD (grows back to the principal pre-tax) and the remainder in a Nifty ETF. **Same promise as the MLD**, so remaining differences are cost, tax and credit risk. The ETF earns the **total return** (dividends) while the MLD references the **price index**: another hidden cost of the note.
> *"I compared against a do-it-yourself version with identical protection, so only cost, tax and credit risk remain."*

#### Decision 10: Two measures: risk-neutral for pricing, real-world for the client ⭐
| Alternative | Why rejected |
|---|---|
| One drift for both | **Classic error.** Pricing must use the risk-free drift (no-arbitrage: otherwise you could hedge and lock in profit). Client outcomes need realistic expected returns including a risk premium. |
| Historical Nifty CAGR | Highly sensitive to the start/end window. |

**Chosen:** real-world expected total return `μ = r + equity risk premium` (explicit, adjustable). Re-run with different ERPs to test robustness.
> *"Prices use risk-neutral drift; client outcomes use realistic returns. Mixing the two is a basic error."*

#### Decision 11: Return model: GBM (lognormal)
| Alternative | Why not (yet) |
|---|---|
| Historical bootstrap | More realistic tails, but the Nifty has only a handful of non-overlapping 3-year windows, which is too little data. |
| Merton jump-diffusion | Captures crashes but adds hard-to-estimate parameters. |
| GARCH | Captures volatility clustering; overkill for a hold-to-maturity 3-year question. |

**Why chosen:** consistent with Part A. **Know the direction of the bias:** GBM under-states crashes, crashes hurt the ETF most and the MLD least (it's floored), so GBM is **conservative against the MLD**.
> *"GBM under-states crashes, which biases my conclusion against the MLD, so it's a conservative choice."*

#### Decision 12: Risk measure: Expected Shortfall (primary), VaR, probability of loss
| Measure | Why not primary |
|---|---|
| Volatility | Penalises upside; misreads a floored, asymmetric payoff. |
| Sharpe ratio | Assumes roughly symmetric returns; misleading for option-like payoffs. |
| VaR alone | Only the cut-off: blind to how bad the tail is beyond it; not sub-additive. |
| Max drawdown | Path-dependent; the note is held to maturity and illiquid, so the **terminal** outcome is what the client experiences. |
| **Expected Shortfall** ✅ | Average loss in the worst 5%: captures tail severity, coherent, and the Basel FRTB standard. |

**Horizon:** 3 years (the holding period), not 1-day/10-day trading VaR. **Confidence:** 95%, which is clearer for clients and statistically stable from simulation (99% is the trading/regulatory convention).
> *"The payoff is asymmetric, so volatility and Sharpe mislead; I used ES over the client's actual 3-year horizon."*

#### Decision 13: After-tax comparison (30% slab)
* MLD gain → slab rate (post-April-2023 regime)
* Equity ETF gain (>12 months) → 12.5% above ₹1.25 lakh exemption
* FD interest → slab rate, **taxed annually on accrual** (effective growth `1 + r(1 − slab)`)
* Cess/surcharge ignored; losses not offset (stated simplifications)

| Alternative | Why rejected |
|---|---|
| Pre-tax only | Misleading in India: the 2023 tax change is exactly why MLD demand fell. |
| Full tax engine (surcharge, harvesting) | Detail that doesn't change the ranking; slab vs 12.5% drives the result. |

> *"Clients keep after-tax money. At a 30% slab, the MLD is taxed at more than twice the ETF's rate."*

#### Decision 14: Credit risk: reduced-form hazard rate from the same spread
`λ ≈ spread / (1 − recovery)`, `PD(T) = 1 − e^(−λT)`; on default the client receives `recovery × principal`.

| Alternative | Why rejected |
|---|---|
| Ignore default | Misses the note's biggest hidden risk. |
| Scenario only | Shows severity, not likelihood (a 0%-recovery stress is still reported). |
| Structural (Merton) model | Needs issuer balance-sheet data. |

**Why chosen:** the **same spread** prices the bond (Part A) and drives default risk (Part B), so the two halves are consistent. Spread-implied PDs are risk-neutral (they include a risk premium), so they **overstate** real-world default rates: conservative. Default is assumed independent of the Nifty (no wrong-way risk): a stated limitation.
> *"I backed out default probability from the same spread I priced with, so pricing and risk agree."*

#### Decision 15: Stack: Python core, Excel output
| Alternative | Why rejected |
|---|---|
| Excel/VBA only | Slow for 10⁵-10⁷ paths; hard to test. |
| C++ | Faster but unnecessary at this scale (10M paths ≈ 0.1 s in NumPy); slower to develop. |

Excel output (`mld_analysis.xlsx`) is produced because desks consume results in Excel.

---

## 7. CPU optimisation

Target: commodity laptops / 2-core cloud machines, **no GPU**.

| # | Technique | Where | Effect |
|---|---|---|---|
| 1 | **Terminal-value simulation** (exact GBM distribution) | `gbm.py` | One random draw per path instead of ~756 daily steps. Biggest single saving. |
| 2 | **Vectorisation** (no Python loops on the hot path) | everywhere | NumPy runs in C; measured **~40× faster** than a pure-Python loop for 200k paths. |
| 3 | **Common random numbers** | `GBMTerminalSimulator.normals` | Normals drawn once and reused for risk-neutral and both real-world scenarios. Extra scenarios cost one `exp` pass, and comparisons aren't polluted by sampling noise. |
| 4 | **Antithetic variates** | `_draw()` | Half the RNG calls, lower variance for monotone payoffs. |
| 5 | **PCG64 generator** (`np.random.default_rng`) | `gbm.py` | Faster and statistically stronger than legacy Mersenne Twister. |
| 6 | **In-place ufuncs** (`out=`) | `growth()`, `streaming_price()` | Avoids temporary arrays and allocation churn. |
| 7 | **Streaming / chunked estimator** | `streaming_price()` | O(1) memory: 10M+ paths in 500k chunks that fit RAM/cache; only running sums are kept. |
| 8 | **O(n) quantiles** with `np.partition` | `metrics.py` | VaR/ES/percentiles via selection, not a full O(n log n) sort; one partition yields all order statistics. |
| 9 | **Broadcast sensitivity grids** | `participation_grid()` | 41×41 vol × spread grid in a single vectorised call. |
| 10 | **`scipy.special.ndtr`** instead of `scipy.stats.norm.cdf` | `black_scholes.py` | Raw C ufunc; avoids distribution-object overhead. |
| 11 | **Thread pinning** (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) | `main.py` | Workload is element-wise ufuncs, not BLAS; pinning avoids thread oversubscription on small CPUs. |
| 12 | **Closed-form solver** | `solve_participation()` | No iterative root-finding (Decision 7). |
| 13 | **Bernoulli default draw** (`U < PD`) | `credit.py` | Equivalent to simulating default times, without a `log` per path. |
| 14 | **Headless plotting** (`Agg` backend) | `report.py` | No GUI dependencies; runs on servers. |

**Measured on a 2-core cloud VM and a Windows laptop (ranges show the spread):**

| Task | Time |
|---|---|
| All computation (pricing, Greeks, MC validation, convergence up to 2M paths, 41×41 grid, suitability, breakeven), 200k paths | ~0.5 s |
| Writing 3 PNG charts + Excel workbook (matplotlib text rendering dominates; first run also builds the font cache) | ~1-4 s |
| Streaming MC price, 1M paths | ~0.02-0.04 s |
| Streaming MC price, 10M paths | ~0.1-0.4 s |
| Pure-Python loop vs NumPy, 200k paths | 0.10 s vs 0.003 s |

**Why not multiprocessing / Numba / GPU?** At these sizes the work is already memory-bandwidth-bound C code. Process pools add pickling and start-up overhead larger than the computation, and GPUs add transfer overhead. They become worthwhile for path-dependent products with daily steps (autocallables), where Numba `@njit(parallel=True)` would be the next step.

---

## 8. Outputs & how to read them

| File | Contents |
|---|---|
| Console | Participation, bond/option PV, Greeks, DV01, MC check, suitability table, PD, breakeven participation |
| `output/participation_sensitivity.png` | Participation vs implied vol, and vs issuer spread |
| `output/mc_convergence.png` | Monte Carlo price ± 95% CI converging to Black-Scholes as paths increase |
| `output/post_tax_distributions.png` | Overlaid 3-year post-tax return histograms for the three strategies |
| `output/mld_analysis.xlsx` | Sheets: Structuring, MC_validation, MC_convergence, Suitability, Credit, Participation_grid |

**Reading the risk table:** `var` and `es` are expressed as **losses** (positive = loss). A **negative** VaR/ES (as for the DIY strategy) means that even the worst 5% of outcomes are **gains**.

**Reading the charts:**
* *Higher vol → lower participation:* options cost more, so the fixed budget buys fewer.
* *Higher issuer spread → higher participation:* the bond leg is cheaper, freeing budget for options, **but the client is paid that extra participation for taking more default risk**. Part B shows this trade-off.

---

## 9. Sample results (placeholder inputs)

> Inputs: G-sec 6.5%, spread 200 bp, vol 16%, div yield 1.3%, margin 2%, ERP 5%, FD 7%, 30% slab, 40% recovery, 200k paths. **Replace inputs with live data before using these numbers.**

**Part A:** participation **≈ 112%** · bond leg 0.777 · ATM call 0.181 · note PV 0.980 (= 1 − margin ✔) · DV01 ≈ −₹0.005 per ₹100 per bp (bump = analytic ✔) · MC 0.1816 ± 0.0006 vs BS 0.1812 ✔

**Part B (3-year post-tax):**

| Strategy | Mean | Median | P(loss) | 95% VaR | 95% ES |
|---|---|---|---|---|---|
| Nifty MLD | 21.0% | 20.1% | 9.5% | 60% | 60% |
| DIY: FD floor + Nifty ETF | 19.9% | 19.1% | 0% | −9.9% (gain) | −8.3% (gain) |
| 100% Nifty ETF | 36.6% | 32.4% | 13.8% | 14.4% | 23.5% |

**Interpretation:** the MLD's slightly higher average comes almost entirely from the issuer's funding benefit, which is **compensation for default risk**. Once default is simulated, the MLD carries a ~9.5% (risk-neutral, conservative) chance of losing 60%, while the DIY alternative with the same protection never loses money. **Breakeven participation ≈ 107%** (solved exactly with Brent's method on the shared scenarios): offered below that, the MLD's mean after-tax return trails the DIY portfolio even before counting its tail risk. Conclusion for a 30%-slab client: the MLD is only suitable if the issuer is high-quality *and* the participation is clearly above breakeven.


### 9b. Results on market data as of 4 Dec 2026

> Inputs (`config.live.json`): 3y G-sec 6.94%, NBFC spread 150 bp, implied vol 14.0%, dividend yield 1.32%, 3y FD 6.30%, ETF TER 0.05%; ERP 5% (assumption), 30% slab, 40% recovery, 200k paths.
> Implied vol: NSE option chain, 28-Dec-2027 expiry (longest liquid tenor, ~1.06y), ATM interpolated between the 25,500 and 26,000 strikes, call/put midpoint, Nifty 25,698.90 at 3:40 pm (https://www.nseindia.com/option-chain). India VIX that day: 15.01 (context only).
> Run: `python main.py --config config.live.json --out output_live`

**Part A:** participation **≈ 113%** · bond leg 0.779 · ATM call 0.178 · note PV 0.980 ✔ · DV01 ≈ −₹0.004 per ₹100 per bp (bump = analytic ✔) · MC 0.1782 ± 0.0005 vs BS 0.1778 ✔

**Part B (3-year post-tax):**

| Strategy | Mean | Median | P(loss) | 95% VaR | 95% ES |
|---|---|---|---|---|---|
| Nifty MLD | 23.9% | 23.8% | 7.2% | 60% | 60% |
| DIY: FD floor + Nifty ETF | 18.5% | 17.9% | 0% | −10.3% (gain) | −8.8% (gain) |
| 100% Nifty ETF | 38.3% | 35.0% | 9.2% | 7.4% | 16.1% |

**Breakeven participation ≈ 92%**, well below the 113% offered.

**What changed compared with the example inputs:** the 3-year FD rate (6.30%) is now *below* the G-sec yield (6.94%), and the issuer funds at G-sec + 150 bp. Protecting ₹100 via an FD costs ≈ ₹83.3, versus ≈ ₹77.9 for the issuer's bond leg, so the DIY portfolio has much less left over for equity. On these inputs the MLD beats the DIY alternative on mean after-tax return by ~5 points. The trade-off is the credit tail: a 7.2% (spread-implied, risk-neutral) chance of losing 60%, which the DIY portfolio never has.

**Tenor caveat (Decision 5):** 14% is a ~1-year implied vol used for a 3-year option. At 16.5% (the long-run historical vol; thinly traded 2028-29 quotes were ~16-17%) participation falls to **≈ 106%**, and the MLD still beats DIY on mean (22.7% vs 18.5%, breakeven ≈ 89%). The ranking is robust to this input.

**Updated conclusion:** whether the MLD is suitable now depends on the client's tolerance for issuer credit risk, not on the return trade-off. It suits a 30%-slab client who accepts NBFC default risk, ideally with a high-quality issuer. For a client who needs zero credit risk, the DIY portfolio is still the right choice.

---

## 10. Validation & tests

```bash
python -m pytest -q
```

| Test | What it proves |
|---|---|
| Put-call parity | Black-Scholes implementation is internally consistent |
| Implied-vol round trip | Brent solver recovers the input vol to 1e-8 |
| Par → continuous conversion | Compounding convention is correct |
| Note PV = 1 − margin | Participation solver is exact |
| MC within 4 standard errors of BS | Simulator is unbiased |
| DV01 bump ≈ analytic | Rate sensitivity is right |
| Vectorised grid = scalar solver | Broadcasting code matches the reference |
| ES ≥ VaR | Risk metrics respect theory |
| Credit triangle | Hazard rate and PD formulas are correct |
| Breakeven participation | Brent solution really equalises MLD and DIY mean post-tax values |

---

## 11. Limitations

| Limitation | Direction of bias |
|---|---|
| Constant volatility (no skew) | Small for an ATM call; material for barrier products (future work: Heston) |
| GBM under-states crashes | **Against** the MLD (crashes hurt the ETF more), so the conclusion is conservative |
| Spread-implied (risk-neutral) PD | Overstates real-world default, **against** the MLD |
| No wrong-way risk (defaults independent of Nifty) | **In favour of** the MLD: in reality NBFC stress and equity crashes coincide |
| Flat rate and flat spread | Negligible for a single cash flow; matters for coupon-paying notes |
| Par yield used as zero rate | A few bp |
| Simplified tax (no surcharge/cess; FD taxed on accrual approximation) | Small; same direction for all strategies |
| No secondary-market liquidity | **In favour of** the MLD: in practice early exit is costly |
| Equity risk premium is an assumption | Key driver; test several values |

---

## 12. Future work
1. **Phoenix autocallable** with daily knock-in monitoring (path simulation + Numba)
2. **Heston / SVI-fitted local vol** calibrated to NSE option data; quantify model risk
3. **Historical / block bootstrap** scenarios and Indian stress tests (2008, 2013 taper tantrum, 2016 demonetisation, 2018 IL&FS, March 2020, June 2024 election-results day)
4. **Wrong-way risk:** correlate issuer default with Nifty drawdowns
5. **Delta-hedging backtest** with Nifty futures (lot sizes, STT, transaction costs)
6. **GIFT City USD quanto note** (Nifty / S&P 500 worst-of) for Indian HNIs under LRS
7. **Black-Litterman multi-asset portfolio** with the MLD as one sleeve
8. Excel front-end via **xlwings** (inputs in Excel, Python engine)

---

## 13. Glossary (for beginners)

| Term | Meaning |
|---|---|
| **MLD** | Market-Linked Debenture: a debt security whose return depends on an index (here the Nifty 50) |
| **Participation rate** | Share of the Nifty's gain the investor receives (112% → a 10% Nifty rise pays 11.2%) |
| **Zero-coupon bond** | Pays a single amount at maturity, no interim interest |
| **Call option** | Right to the upside above a strike level |
| **Implied volatility** | The volatility that makes Black-Scholes match the market price of an option |
| **Risk-neutral vs real-world** | Pricing assumes everything grows at the risk-free rate; real-world uses realistic expected returns |
| **Delta / Vega / DV01** | Value change for a 1% Nifty move / a 1-point vol move / a 1 bp rate move |
| **VaR (95%)** | Loss level exceeded in only 5% of outcomes |
| **Expected Shortfall (95%)** | Average loss in the worst 5% of outcomes |
| **Hazard rate** | Instantaneous default intensity implied by a credit spread |
| **Funding benefit** | An issuer with a higher spread discounts the bond leg more steeply, leaving more budget for options |
| **Common random numbers** | Reusing the same random draws across scenarios so differences reflect the scenario, not noise |

---

## 14. Disclaimer

Educational project. All default inputs are illustrative placeholders, and tax rules are simplified and must be checked against the current Finance Act. Nothing here is investment, tax or legal advice.
