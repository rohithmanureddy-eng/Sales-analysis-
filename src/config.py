"""
Sales Analysis & Prediction System - Configuration & Centralized Paths
"""
import os

# Base paths
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)

# Core directories
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Ensure output directories exist
for directory in [DATASET_DIR, CHARTS_DIR, REPORTS_DIR, MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Dataset file paths
RAW_DATA_PATH = os.path.join(DATASET_DIR, "commonsales22.csv")
CLEANED_DATA_PATH = os.path.join(DATASET_DIR, "cleaned_sales.csv")
MONTHLY_SALES_PATH = os.path.join(DATASET_DIR, "monthly_sales.csv")
DAILY_SALES_PATH = os.path.join(DATASET_DIR, "daily_sales.csv")
FUTURE_FORECAST_PATH = os.path.join(DATASET_DIR, "future_forecast_2018_2027.csv")
EXTENDED_TIMELINE_PATH = os.path.join(DATASET_DIR, "extended_sales_timeline_2014_2027.csv")
PREDICTION_RESULTS_PATH = os.path.join(DATASET_DIR, "prediction_results.csv")
PREVIOUS_PREDICTIONS_PATH = os.path.join(DATASET_DIR, "previous_prediction_results.csv")
SEASONAL_PREDICTIONS_PATH = os.path.join(DATASET_DIR, "seasonal_prediction_results.csv")

# Model paths
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_sales_model.pkl")
MODEL_METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

# Report file paths
REGION_ANALYSIS_PATH = os.path.join(REPORTS_DIR, "region_analysis.csv")
CATEGORY_ANALYSIS_PATH = os.path.join(REPORTS_DIR, "category_analysis.csv")
MODEL_EVALUATION_PATH = os.path.join(REPORTS_DIR, "model_evaluation.csv")
CUSTOMER_RFM_REPORT_PATH = os.path.join(REPORTS_DIR, "customer_rfm.csv")
SUBCATEGORY_REPORT_PATH = os.path.join(REPORTS_DIR, "subcategory_analysis.csv")

# Frontend paths
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
FRONTEND_HTML = os.path.join(FRONTEND_DIR, "index.html")

# Visualization output paths
MODEL_COMPARISON_CHART_PATH = os.path.join(CHARTS_DIR, "model_comparison.png")

# Data schema definitions
DATE_COLUMNS = ["Order Date", "Ship Date"]
NUMERIC_COLUMNS = ["Sales", "Quantity", "Discount", "Profit"]
