 # AI-Driven Factor Portfolios

> *From CAPM to AI-Driven Factor Portfolios: a reproducible research case study

This repository delivers an end-to-end research and production template that evolves classical asset pricing models (CAPM, Fama–French) into AI-augmented factor portfolios using modern NLP, representation learning, and reinforcement learning.

## System Overview

```
Datasets ➜ Data Lake ➜ Feature Fabric ➜ (Classical Factors | NLP/LLM Pipelines | Similarity Learning)
         ➜ Alpha Estimation ➜ Portfolio Construction & Risk ➜ Backtesting ➜ Tracking & Reports ➜ Serving
```

### Key Capabilities

- **Classical Baselines:** CAPM & Fama–French estimation, cross-sectional style factors, risk premia replication.
- **AI Feature Fabric:** FinBERT sentiment, LLM embeddings, thematic clustering, similarity learning (SimNet).
- **Unified Alpha Model:** Modular learner combining classical and AI-derived features under strict point-in-time rules.
- **Portfolio Engine:** Mean–variance optimization, risk controls, optional RL allocator, realistic cost modeling.
- **Backtesting & Reporting:** Walk-forward simulation, factor attribution, SHAP explainability, stress tests.
- **MLOps Ready:** Hydra configs, MLflow tracking, DVC data versioning, CI hooks, FastAPI serving template.

## Repository Layout

```
ai_factor_portfolios/
├─ configs/                # Hydra configs for data, features, models, portfolio
├─ data/                   # DVC-controlled data lake (gitignored)
├─ docs/                   # Whitepaper notes, diagrams
├─ notebooks/              # Reproducible research notebooks
├─ src/                    # Library code (packaged)
│   ├─ data/               # ETL and dataset assembly
│   ├─ features/           # Classical and AI feature builders
│   ├─ models/             # Factor models, similarity learning, RL
│   ├─ portfolio/          # Optimization, risk, constraints
│   ├─ backtest/           # Simulation engine and reporting
│   ├─ utils/              # IO, logging, reproducibility helpers
│   └─ api/                # FastAPI serving endpoints
├─ tests/                  # Unit and integration tests
├─ pyproject.toml          # Project metadata and dependencies
├─ dvc.yaml                # Data and pipeline stages (skeleton)
├─ Makefile                # Common developer workflows
└─ README.md               # You are here
```

## Getting Started

```bash
git clone <repo>
cd ai_factor_portfolios
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Install optional developer tooling:

```bash
pip install -e .[dev]
pre-commit install
```

### Data Initialization

1. Configure credentials for CRSP/Compustat/SEC/FRED (see `configs/data.yaml`).
2. Use `dvc pull` (or `make data-prototype`) to retrieve pinned snapshots.
3. Prototype-only workflows can rely on public `yfinance` and EDGAR data.

### Reproducible Runs

```bash
make experiment RUN=baseline_ff5
make experiment RUN=ablation_finbert
make backtest RUN=unified_ai --start 2015-01-01 --end 2024-12-31
```

Metrics and artifacts are logged to MLflow (set `MLFLOW_TRACKING_URI`).

## Research Roadmap

| Phase | Focus                                      | Deliverables                                       |
| ----- | ------------------------------------------ | -------------------------------------------------- |
| 1     | Classical replication & baseline backtest  | FF5 verification, risk model, reports              |
| 2     | FinBERT sentiment & NLP features           | Sentiment alpha notebook, feature store tables     |
| 3     | LLM embeddings & thematic clustering       | Theme catalogue, similarity graphs                 |
| 4     | SimNet similarity learning                 | Asset embeddings, peer analysis, diversification   |
| 5     | Unified alpha & portfolio optimization     | Combined signals, MV/RL backtests, cost analytics  |
| 6     | Serving & whitepaper                       | API endpoints, dashboards, publication-ready draft |

## Governance & Controls

- **Point-in-time integrity:** enforced by `src/utils/ptit.py`.
- **Risk-first design:** turnover, leverage, drawdown, ADV constraints configurable.
- **Model risk documentation:** `docs/model_risk/` templates (populate during validation).
- **Compliance:** logging of data lineage, prompt usage, and licensing constraints.

## Contributing

1. Create feature branch.
2. Run `make lint test`.
3. Submit PR with experiment logs and backtest summary.

## License & Attribution

Open Source, please contact in case of usage or collaboration.
