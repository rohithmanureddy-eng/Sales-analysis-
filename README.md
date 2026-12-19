# Sales Analysis & Prediction System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Library-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Data-Pandas-navy.svg)](https://pandas.pydata.org/)
[![Status](https://img.shields.io/badge/Pipeline-Operational-brightgreen.svg)]()

An end-to-end retail commercial analytics and machine learning pipeline that transforms raw sales transaction logs into business insights, 15 visual dashboards, and time-series sales forecasting models.

---

## Architecture & Directory Structure

```
Sales-Analysis-Prediction/
├── main.py                     # Master CLI pipeline runner (one-command execution)
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation & usage guide
├── .gitignore                  # Git cache & environment exclusions
├── Sales_Analysis_and_Prediction_Comprehensive_Plan.pdf  # Technical audit & plan
│
├── dataset/                    # Data storage layer
│   ├── commonsales22.csv       # Raw transactional data (9,994 records)
│   ├── cleaned_sales.csv       # Preprocessed and validated data
│   ├── monthly_sales.csv       # 48-month aggregated time series
│   ├── prediction_results.csv  # Latest model test actual vs predicted
│   ├── previous_prediction_results.csv  # Baseline linear test logs
│   └── seasonal_prediction_results.csv  # Seasonal model test logs
│
├── charts/                     # 16 visual plots & charts (.png)
│   ├── monthly_sales_trend.png
│   ├── model_comparison.png
│   ├── sales_vs_profit.png
│   └── ... (16 charts total)
│
├── models/                     # Trained ML model artifacts
│   └── best_sales_model.pkl    # Serialized scikit-learn model
│
├── frontend/                   # Interactive Web Dashboard (v3.0 Enterprise)
│   ├── index.html              # 8-tab dashboard shell (Tailwind + Chart.js)
│   └── static/enterprise.js    # Modular Deep Analytics, RFM, Simulator & Anomaly UI
│
├── reports/                    # Exported metric summaries (.csv)
│   ├── category_analysis.csv
│   ├── region_analysis.csv
│   ├── customer_rfm.csv        # Full RFM customer segmentation export
│   └── model_evaluation.csv    # 9-model CV + holdout benchmark
│
└── src/                        # Modular Python source code
    ├── __init__.py             # Package marker
    ├── config.py               # Centralized paths and configurations
    ├── data_store.py           # Thread-safe mtime-aware cached data layer
    ├── analytics_engine.py     # RFM, discounts, anomalies, insights & simulator
    ├── advanced_model_training.py  # 9-model benchmark, CV, CI bounds & forecasting
    ├── api.py                  # FastAPI v3.0 REST server (GZip + caching)
    ├── data_cleaning.py        # Stage 1: Data ingestion & validation
    ├── sales_analysis.py       # Stage 2: KPI & business analytics
    ├── sales_visualization.py  # Stage 3: Chart generation across 15 dimensions
    ├── sales_prediction.py     # Stage 4: Feature engineering & model training
    ├── model_evaluation.py     # Stage 5A: MAE & R² comparative benchmarking
    ├── save_evaluation.py      # Stage 5B: Metrics export to reports/
    ├── model_comparison.py     # Stage 5C: Actual vs predicted plot
    └── test_saved_model.py     # Stage 6: Inference on new input steps
```

---

## Quickstart & Installation

### 1. Clone & Set Up Environment
```bash
git clone <repository-url>
cd Sales-Analysis-Prediction

# Optional: Create and activate a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Full-Stack Web Dashboard & API
```bash
# Start the FastAPI backend and interactive frontend
python run_server.py
```
Open in your browser:
- **Interactive Web Dashboard**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Run the CLI Pipeline with One Command
```bash
python main.py
```

### 4. Run Advanced Multi-Model Benchmarking
```bash
# Trains Linear, Ridge, Random Forest, Gradient Boosting, and Ensemble
python main.py --advanced-train
```

### 3. Run Individual Pipeline Stages
```bash
# Clean the raw dataset
python main.py --clean

# Generate business analysis reports
python main.py --analyze

# Render all 15 visual charts into charts/
python main.py --visualize

# Train the ML model and save best_sales_model.pkl
python main.py --train

# Evaluate model metrics (MAE, R²) and save reports
python main.py --evaluate

# Run sample model inference for Month 49
python main.py --test

# Display charts interactively in pop-up windows
python main.py --show-plots
```

---

## Key Business Insights

- **Total 4-Year Revenue**: \$2,297,200.86
- **Total Operating Profit**: \$286,397.02 (12.47% margin)
- **Top Region**: West (\$725,457.82 revenue, \$108,418.45 profit)
- **Top Category**: Technology (\$836,154.03 revenue, \$145,454.95 profit)
- **Predictive Accuracy (v3.0 Champion — `Hybrid Ensemble: ElasticNet+Ridge+Huber+ET`)**:
  - **Holdout $R^2$ = `0.6685`** | **MAE = \$12,925.36** | **RMSE = \$14,370.20** | **MAPE = `20.68%`**
  - **3-Fold `TimeSeriesSplit` CV $R^2$ = `0.6321`** (nearly **2×** more stable than tree-only models) | **CV MAE = \$11,965.25**
- **New Enterprise Suites (v3.0)**:
  - **Deep Commercial Analytics** — Sub-category profitability, customer segments, state rankings, shipping efficiency, discount elasticity & top loss-making products
  - **Customer RFM Segmentation** — Recency/Frequency/Monetary scoring across 793 customers with CSV export
  - **What-If Scenario Simulator** — Live growth, discount, Q4 surge & margin levers against baseline forecast
  - **Auto-Insights & Z-Score Anomaly Detector** — Executive diagnostics and configurable spike/dip detection
  - **Forecast Breakdown** — Projected revenue & profit mix by Category, Region & Segment with empirical 80%/95% confidence intervals

---

## License
MIT License.
