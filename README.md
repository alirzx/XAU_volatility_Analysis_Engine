# XAUUSD Volatility Forecasting System

A production-oriented, multi-timeframe machine learning pipeline for forecasting **realized volatility of XAUUSD (Gold/USD)** using leakage-safe, causal, and modular financial time-series architecture.

This module is part of a larger research and trading system designed for:

- multi-task market intelligence (regime, direction, volatility, uncertainty)
- hierarchical time-series modeling
- SSL-based latent market representation learning
- eventual integration into a unified “Line B” trading intelligence architecture

---

# 1. Project Vision

Financial markets are not stationary supervised learning problems. They are **dynamic, regime-switching stochastic systems** with strong temporal dependencies, nonlinear volatility clustering, and multi-scale structure.

This project reframes volatility forecasting from a simple regression task into a **causal, multi-timeframe representation learning system**.

The core objective is:

> Forecast future realized volatility of XAUUSD in a leakage-safe, multi-resolution, and model-agnostic way that supports deep learning evolution (LSTM → GRU → TCN → Transformer → SSL).

Rather than building a single model, the system builds a **research-grade infrastructure** capable of supporting many models and future extensions without redesign.

---

# 2. What This System Solves

This module addresses key problems that typically break financial ML systems:

- data leakage from naive time splitting
- inconsistent multi-timeframe alignment
- non-reproducible feature engineering pipelines
- lack of causal structure in preprocessing
- inability to scale to deep sequence models
- brittle research notebooks that cannot evolve into production systems

Instead, this system introduces:

- strict chronological data handling
- modular feature pipelines
- per-timeframe feature isolation
- walk-forward training compatibility
- unified sequence builder for deep learning
- scalable architecture for multi-task learning expansion

---
## Future Realized Volatility Target

The core prediction objective of the framework is **future realized volatility forecasting** over a forward horizon \( H \).

Future realized volatility is defined as:

$$
RV_{t,H} =
\sqrt{
\sum_{i=1}^{H}
r_{t+i}^{2}
}
$$

where:

- \( r_{t+i} \) denotes the future log return at timestep \( t+i \)
- \( H \) is the forecasting horizon
- \( RV_{t,H} \) represents the realized volatility observed after time \( t \)

Log returns are computed as:

$$
r_t =
\log\left(
\frac{P_t}{P_{t-1}}
\right)
$$

where \( P_t \) denotes the closing price at timestep \( t \).

### Why Realized Volatility?

Unlike directional price forecasting, realized volatility models the **magnitude of market movement** independent of direction. This formulation is widely adopted in quantitative finance because it:

- captures latent market uncertainty
- reduces directional noise in price series
- aligns with institutional risk modeling workflows
- produces smoother regression targets for deep learning
- preserves temporal structure across multi-timeframe sequences

### Multi-Horizon Forecasting

The framework supports multiple volatility horizons, enabling both short-term and medium-term forecasting regimes.

Examples include:

- \( H = 48 \) → short-term realized volatility
- \( H = 192 \) → medium-term realized volatility

This design also enables future extensions such as:

- multi-task volatility prediction
- probabilistic volatility estimation
- regime-aware forecasting
- transformer-based temporal volatility modeling
---

# 4. Multi-Timeframe Architecture

The system is explicitly designed around **hierarchical market timeframes**:

| Timeframe | Role |
|----------|------|
| 5m       | microstructure / local volatility |
| 15m      | short-term trend + volatility |
| 1h       | regime structure |
| 4h       | macro volatility cycles |

All modeling is synchronized using **5-minute as the master clock**, ensuring:

- consistent temporal alignment
- reduced microstructure noise
- stable volatility clustering
- compatibility with sequence models

Each timeframe is processed independently and later fused during sequence construction.

---

# 5. Repository Architecture

The repository follows a strict modular, package-oriented design:

```text
XAU_Volatility_Forecasting/
│
├── configs/                # YAML-driven configuration system
├── data/                   # raw, interim, features, sequences, artifacts
├── logs/                   # pipeline logs
├── reports/                # evaluation outputs
├── tests/                  # unit + integration tests
│
├── src/
│   ├── data/               # ingestion, validation, synchronization
│   ├── features/           # volatility, momentum, targets
│   ├── preprocessing/      # cleaning, scaling, splitting
│   ├── sequence/           # multi-timeframe sequence builder
│   ├── models/             # deep learning architectures
│   ├── training/           # walk-forward training engine
│   ├── evaluation/         # metrics + evaluation pipeline
│   ├── inference/          # rolling forecasting system
│   └── utils/              # logging + config utilities
````

This structure ensures:

* strict separation of concerns
* reproducibility of experiments
* scalability to additional tasks (regime, direction, uncertainty)
* clean migration into future multi-task systems

```


# 6. Data Engineering Pipeline (Phase 1 Foundation)

The system begins with a fully controlled data pipeline:

### 6.1 Data Ingestion

CSV-based OHLCV data is loaded per timeframe using a modular loader system. Each dataset is mapped through configuration files to ensure reproducibility.

### 6.2 Validation Layer

Before any transformation, the system enforces:

* schema validation (required OHLCV structure)
* timestamp integrity checks
* monotonic ordering validation
* duplicate detection

This guarantees **causal correctness before feature computation**.

### 6.3 Cleaning & Standardization

Market data is standardized through:

* column normalization
* timestamp parsing (UTC enforced)
* numeric enforcement
* duplicate removal

### 6.4 Gap Analysis

The system evaluates:

* expected vs actual time steps
* missing data ratio
* completeness score per timeframe

This ensures dataset reliability before modeling.

---

# 7. Feature Engineering System

The feature layer is designed around financial signal decomposition:

### Volatility Features

* rolling standard deviation
* realized volatility
* Parkinson volatility estimator

These capture different aspects of market variance:

* close-to-close movement
* high-low intraday range volatility
* statistical dispersion

### Momentum Features

* multi-period returns
* percentage change signals
* log return transformations

### Target Engineering

The system constructs:

* future realized volatility targets
* multi-horizon forecasting labels

All targets are strictly **forward-looking and leakage-safe**.

---

# 8. Sequence Construction (Core Innovation Layer)

A key design element is the **multi-timeframe sequence builder**.

Each training sample contains:

```text
x_5m   → short-term market structure
x_15m  → intermediate trend context
x_1h   → regime-level structure
target → future volatility
```

This allows models to learn:

* microstructure + macrostructure jointly
* cross-timeframe dependencies
* hierarchical temporal representation

This design is explicitly compatible with:

* LSTM / GRU
* TCN architectures
* Transformers
* future multi-branch encoders

---

# 9. Leakage-Safe Preprocessing

A critical design principle is **strict avoidance of data leakage**.

The system enforces:

* chronological splitting only
* scaler fitting on training data only
* no future data propagation
* strict time-index validation
* walk-forward compatibility

This ensures that model evaluation reflects real trading conditions.

---

# 10. Modeling Architecture (Phase 2 Foundation)

The system includes multiple deep learning baselines:

## Recurrent Models

* LSTM
* GRU

Designed for sequential dependency learning.

## Convolutional Temporal Model

* Temporal Convolutional Network (TCN)

Advantages:

* stable gradients
* long receptive field
* parallel training efficiency
* strong performance in volatility forecasting tasks

## Transformer Model

* attention-based encoder
* sequence-wide dependency modeling
* future-ready for multi-task expansion

---

# 11. Training System (Walk-Forward Ready)

The training engine is designed for:

* batch-based PyTorch training
* gradient clipping for stability
* Huber loss optimization (robust to volatility spikes)
* checkpoint saving based on validation performance

It supports:

* LSTM training pipeline
* TCN training pipeline
* Transformer training pipeline
* future GRU extension

The system is structured for **walk-forward training evolution**, enabling realistic financial evaluation.

---

# 12. Evaluation Framework

Model performance is evaluated using:

* RMSE (volatility magnitude error)
* MAE (absolute deviation stability)
* R² score (explanatory power)

This is the first evaluation layer, designed to later expand into:

* regime-based evaluation
* tail-risk sensitivity analysis
* volatility spike detection accuracy
* rolling stability metrics

---

# 13. Rolling Inference System

A real-time inference module supports:

* sequential prediction
* scaler-consistent transformation
* rolling window forecasting
* integration with trained deep models

This is the foundation for:

* live trading systems
* real-time risk estimation
* adaptive forecasting pipelines

---

# 14. Configuration-Driven Design

All system behavior is controlled via YAML:

* data paths
* feature definitions
* rolling windows
* model architectures
* training hyperparameters

This ensures:

* reproducibility
* experiment tracking consistency
* rapid research iteration

---

# 15. Design Philosophy

This system is not a traditional ML project.

It is designed as:

> a modular financial intelligence infrastructure

The key principles are:

* causality over convenience
* reproducibility over speed hacks
* modularity over monolithic design
* scalability over single-model optimization
* research-grade structure over notebook experimentation

---

# 16. Future Roadmap

This volatility module is the first stage of a larger system.

Next phases include:

### Phase 3 — Advanced Modeling

* multi-branch encoders
* cross-timeframe attention fusion
* SSL pretraining for market embeddings
* latent representation learning

### Phase 4 — Multi-Task System

* regime classification head
* direction prediction head
* volatility prediction head
* uncertainty estimation head

### Phase 5 — Line B Integration

* unified market intelligence model
* shared encoder architecture
* reinforcement learning trading layer
* adaptive decision-making system

---

# 17. Summary

This repository implements a **full production-grade volatility forecasting pipeline** for XAUUSD, combining:

* multi-timeframe causal data architecture
* leakage-safe feature engineering
* deep learning-ready sequence construction
* modular training and evaluation system
* scalable model design (LSTM → GRU → TCN → Transformer)

It serves as the foundational layer for a larger multi-task financial intelligence system capable of evolving into advanced market representation learning and decision-making architectures.

---

# 18. Final Note

This system is intentionally designed to evolve.

Every component — from feature engineering to sequence construction — is structured so it can be reused in:

* multi-task learning
* latent space modeling
* regime detection systems
* reinforcement learning trading agents

It is not an endpoint.

It is the **base layer of a full financial AI architecture**.
