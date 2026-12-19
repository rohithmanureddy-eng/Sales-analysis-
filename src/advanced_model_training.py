"""
Sales Analysis & Prediction - Multi-Metric Advanced Model Training & Forecasting Engine

Implements:
1. Historical Sales Analysis & Growth Trajectory Modeling (CAGR + damped momentum)
2. Monthly Seasonality Multipliers (Derived from 2014-2017 monthly performance)
3. Multi-Metric Projection: Sales, Net Profit, Order Volume, Quantity, Margin %, AOV
4. 8-Model Machine Learning Benchmark with TimeSeriesSplit CV + RMSE, MAE, MAPE, R²
5. Empirical 80% / 95% Prediction Intervals derived from out-of-sample residuals
6. 10-Year Clean Future Dataset Generation (2018 through 2027 — 120 unique monthly rows)
7. Category & Region Forecast Breakdown Engine
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List, Tuple

from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression, Ridge
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from src import config, data_store
except ImportError:
    import config
    import data_store

MONTH_FULL = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

DEFAULT_RESIDUAL_PCT = 0.14


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    non_zero = y_true != 0
    if not np.any(non_zero):
        return 0.0
    return float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0)


def _get_residual_pct() -> float:
    """Return empirical relative residual std (std / mean actual) from saved model metadata."""
    try:
        meta = data_store.get_model_metadata()
        val = meta.get("uncertainty", {}).get("relative_residual_std")
        if isinstance(val, (int, float)) and 0.02 <= val <= 0.60:
            return float(val)
    except Exception:
        pass
    return DEFAULT_RESIDUAL_PCT


def _confidence_bounds(value: float, step: int, rel_std: float) -> Dict[str, float]:
    """Compute horizon-widening 80% and 95% intervals from empirical relative residual std."""
    horizon_months = max(0, step - 48)
    # Uncertainty grows gently with forecast horizon (square-root scaling capped)
    scale = 1.0 + min(0.85, 0.06 * np.sqrt(horizon_months))
    sigma = value * rel_std * scale
    return {
        "ci80_lower": round(max(0.0, value - 1.2816 * sigma), 2),
        "ci80_upper": round(value + 1.2816 * sigma, 2),
        "ci95_lower": round(max(0.0, value - 1.96 * sigma), 2),
        "ci95_upper": round(value + 1.96 * sigma, 2),
    }


def engineer_multi_metric_dataset() -> pd.DataFrame:
    """Generates monthly historical dataset (2014-2017) with Sales, Profit, Orders, Quantity."""
    raw_df = data_store.get_cleaned_sales()

    monthly = (
        raw_df.groupby("Month", as_index=False)
        .agg({
            "Sales": "sum",
            "Profit": "sum",
            "Quantity": "sum",
            "Order ID": "nunique",
        })
        .rename(columns={"Order ID": "Orders"})
        .sort_values("Month")
        .reset_index(drop=True)
    )

    monthly["Sales"] = monthly["Sales"].round(2)
    monthly["Profit"] = monthly["Profit"].round(2)
    monthly["Margin_Pct"] = np.where(
        monthly["Sales"] != 0,
        ((monthly["Profit"] / monthly["Sales"]) * 100).round(2),
        0.0,
    )
    monthly["Avg_Order_Value"] = np.where(
        monthly["Orders"] > 0,
        (monthly["Sales"] / monthly["Orders"]).round(2),
        0.0,
    )

    monthly.to_csv(config.MONTHLY_SALES_PATH, index=False)
    return monthly


def engineer_daily_sales_dataset() -> pd.DataFrame:
    """Generates daily historical dataset (2014-2017) with Sales, Profit, Orders, Quantity."""
    raw_df = data_store.get_cleaned_sales()

    daily = (
        raw_df.groupby(raw_df["Order Date"].dt.date)
        .agg({
            "Sales": "sum",
            "Profit": "sum",
            "Quantity": "sum",
            "Order ID": "nunique",
        })
        .rename(columns={"Order ID": "Orders"})
        .reset_index()
        .rename(columns={"Order Date": "Date"})
    )

    daily["Date"] = pd.to_datetime(daily["Date"])
    daily["Year"] = daily["Date"].dt.year
    daily["Month"] = daily["Date"].dt.month
    daily["Day"] = daily["Date"].dt.day
    daily["Day_Name"] = daily["Date"].dt.day_name()
    daily["Sales"] = daily["Sales"].round(2)
    daily["Profit"] = daily["Profit"].round(2)
    daily["Margin_Pct"] = np.where(
        daily["Sales"] != 0,
        ((daily["Profit"] / daily["Sales"]) * 100).round(2),
        0.0,
    )
    daily["Avg_Order_Value"] = np.where(
        daily["Orders"] > 0,
        (daily["Sales"] / daily["Orders"]).round(2),
        0.0,
    )
    daily["Date"] = daily["Date"].dt.strftime("%Y-%m-%d")

    daily = daily.sort_values(by="Date").reset_index(drop=True)
    daily.to_csv(config.DAILY_SALES_PATH, index=False)
    print(f"Generated {len(daily)} daily sales rows in {config.DAILY_SALES_PATH}")
    return daily


def analyze_historical_patterns(df_cleaned: pd.DataFrame) -> Dict[str, Any]:
    """
    Extracts growth rates, seasonal multipliers, and segment/category/region shares
    from the historical transactional dataset.
    """
    df = df_cleaned
    years = sorted(df["Year"].unique())
    first_yr, last_yr = int(years[0]), int(years[-1])
    span = max(1, last_yr - first_yr)

    yearly_sales = df.groupby("Year")["Sales"].sum()
    yearly_orders = df.groupby("Year")["Order ID"].nunique()
    yearly_qty = df.groupby("Year")["Quantity"].sum()

    sales_cagr = float((yearly_sales.loc[last_yr] / yearly_sales.loc[first_yr]) ** (1 / span) - 1)
    orders_cagr = float((yearly_orders.loc[last_yr] / yearly_orders.loc[first_yr]) ** (1 / span) - 1)
    qty_cagr = float((yearly_qty.loc[last_yr] / yearly_qty.loc[first_yr]) ** (1 / span) - 1)

    total_sales = float(df["Sales"].sum())
    total_qty = float(df["Quantity"].sum())

    monthly_sales_sum = df.groupby("Month_Num")["Sales"].sum()
    seasonal_sales_weights = (monthly_sales_sum / (total_sales / 12)).to_dict()

    monthly_orders_sum = df.groupby("Month_Num")["Order ID"].nunique()
    seasonal_orders_weights = (monthly_orders_sum / (monthly_orders_sum.sum() / 12)).to_dict()

    monthly_qty_sum = df.groupby("Month_Num")["Quantity"].sum()
    seasonal_qty_weights = (monthly_qty_sum / (total_qty / 12)).to_dict()

    monthly_profit_sum = df.groupby("Month_Num")["Profit"].sum()
    monthly_margin_pct = (monthly_profit_sum / monthly_sales_sum * 100).to_dict()

    # Category & Region share profiles (blending recent-year weight 60% + overall 40%)
    def _build_share_profile(col: str) -> Dict[str, Dict[str, float]]:
        overall = df.groupby(col).agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
        recent = df[df["Year"] == last_yr].groupby(col).agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
        overall_share = overall["Sales"] / overall["Sales"].sum()
        recent_share = recent["Sales"] / recent["Sales"].sum()
        profile: Dict[str, Dict[str, float]] = {}
        for key in overall.index:
            blended_share = float(0.6 * recent_share.get(key, overall_share[key]) + 0.4 * overall_share[key])
            margin = float((overall.loc[key, "Profit"] / overall.loc[key, "Sales"]) * 100) if overall.loc[key, "Sales"] else 0.0
            profile[str(key)] = {
                "share": round(blended_share, 4),
                "margin_pct": round(margin, 2),
            }
        return profile

    return {
        "first_year": first_yr,
        "last_year": last_yr,
        "yearly_sales_last": float(yearly_sales.loc[last_yr]),
        "yearly_orders_last": int(yearly_orders.loc[last_yr]),
        "yearly_qty_last": int(yearly_qty.loc[last_yr]),
        "sales_cagr": sales_cagr,
        "orders_cagr": orders_cagr,
        "qty_cagr": qty_cagr,
        "seasonal_sales_weights": seasonal_sales_weights,
        "seasonal_orders_weights": seasonal_orders_weights,
        "seasonal_qty_weights": seasonal_qty_weights,
        "monthly_margin_pct": monthly_margin_pct,
        "category_profile": _build_share_profile("Category"),
        "region_profile": _build_share_profile("Region"),
        "segment_profile": _build_share_profile("Segment"),
    }


def generate_future_timeline_dataset(end_year: int = 2027) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Projects clean, deduplicated future sales (2018-2027) using damped historical CAGR
    combined with empirical monthly seasonality multipliers.
    """
    df_cleaned = data_store.get_cleaned_sales()
    monthly = engineer_multi_metric_dataset()
    patterns = analyze_historical_patterns(df_cleaned)

    curr_annual_sales = patterns["yearly_sales_last"]
    curr_annual_orders = patterns["yearly_orders_last"]
    curr_annual_qty = patterns["yearly_qty_last"]

    future_rows: List[Dict[str, Any]] = []
    step_counter = len(monthly)  # 48

    for year in range(patterns["last_year"] + 1, end_year + 1):
        decay = 0.96 ** (year - (patterns["last_year"] + 1))
        growth_s = max(0.075, patterns["sales_cagr"] * decay)
        growth_o = max(0.075, patterns["orders_cagr"] * decay)
        growth_q = max(0.075, patterns["qty_cagr"] * decay)

        curr_annual_sales *= 1 + growth_s
        curr_annual_orders *= 1 + growth_o
        curr_annual_qty *= 1 + growth_q

        avg_month_sales = curr_annual_sales / 12
        avg_month_orders = curr_annual_orders / 12
        avg_month_qty = curr_annual_qty / 12

        for m in range(1, 13):
            step_counter += 1
            w_sales = patterns["seasonal_sales_weights"].get(m, 1.0)
            w_orders = patterns["seasonal_orders_weights"].get(m, 1.0)
            w_qty = patterns["seasonal_qty_weights"].get(m, 1.0)

            m_sales = round(avg_month_sales * w_sales, 2)
            m_orders = max(10, int(round(avg_month_orders * w_orders)))
            m_qty = max(50, int(round(avg_month_qty * w_qty)))

            m_margin = round(patterns["monthly_margin_pct"].get(m, 12.5), 2)
            m_profit = round(m_sales * (m_margin / 100), 2)
            aov = round(m_sales / m_orders, 2) if m_orders > 0 else 400.0

            future_rows.append({
                "Month": f"{year}-{m:02d}",
                "Month_Name": MONTH_FULL[m - 1],
                "Year": year,
                "Timeline_Step": step_counter,
                "Sales": m_sales,
                "Profit": m_profit,
                "Orders": m_orders,
                "Quantity": m_qty,
                "Margin_Pct": m_margin,
                "Avg_Order_Value": aov,
                "Data_Type": "AI Forecast Projected",
            })

    df_future = pd.DataFrame(future_rows)
    df_future.to_csv(config.FUTURE_FORECAST_PATH, index=False)

    # Historical rows (vectorized build)
    months_split = monthly["Month"].astype(str).str.split("-", expand=True)
    df_hist = pd.DataFrame({
        "Month": monthly["Month"].astype(str),
        "Month_Name": [MONTH_FULL[int(m) - 1] for m in months_split[1]],
        "Year": months_split[0].astype(int),
        "Timeline_Step": np.arange(1, len(monthly) + 1),
        "Sales": monthly["Sales"].round(2),
        "Profit": monthly["Profit"].round(2),
        "Orders": monthly["Orders"].astype(int),
        "Quantity": monthly["Quantity"].astype(int),
        "Margin_Pct": monthly["Margin_Pct"].astype(float),
        "Avg_Order_Value": monthly["Avg_Order_Value"].astype(float),
        "Data_Type": "Historical Actual",
    })

    df_combined = pd.concat([df_hist, df_future], ignore_index=True)
    df_combined.to_csv(config.EXTENDED_TIMELINE_PATH, index=False)

    print(f"Generated {len(df_future)} unique future forecast rows (2018-{end_year}) in {config.FUTURE_FORECAST_PATH}")
    print(f"Generated {len(df_combined)} unique timeline rows ({patterns['first_year']}-{end_year}) in {config.EXTENDED_TIMELINE_PATH}")

    return df_future, df_combined


def _build_feature_frame(monthly: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build a lean, high-signal feature matrix validated via TimeSeriesSplit CV.
    Avoiding wide collinear lags prevents overfitting on short 48-month series.
    """
    df = monthly.copy()
    dt = pd.to_datetime(df["Month"].astype(str))
    df["Month_Number"] = np.arange(1, len(df) + 1)
    df["Month_Name"] = dt.dt.month
    df["Month_Sin"] = np.sin(2 * np.pi * df["Month_Name"] / 12)
    df["Month_Cos"] = np.cos(2 * np.pi * df["Month_Name"] / 12)
    df["Is_NovDec"] = df["Month_Name"].isin([11, 12]).astype(int)
    df["Sales_Lag12"] = df["Sales"].shift(12)
    df["Sales_Roll3"] = df["Sales"].shift(1).rolling(3).mean()

    features = [
        "Month_Number", "Month_Sin", "Month_Cos",
        "Is_NovDec", "Sales_Lag12", "Sales_Roll3",
    ]
    return df.dropna().reset_index(drop=True), features


def train_pipeline() -> Dict[str, Any]:
    """
    Trains & benchmarks 8 regression models using both chronological holdout and
    TimeSeriesSplit cross-validation. Saves champion artifact, metadata, reports,
    and regenerates clean forecast + daily datasets.
    """
    df_cleaned = data_store.get_cleaned_sales()
    patterns = analyze_historical_patterns(df_cleaned)
    monthly = engineer_multi_metric_dataset()

    df_clean, sales_features = _build_feature_frame(monthly)
    split_idx = int(len(df_clean) * 0.75)

    X = df_clean[sales_features]
    y = df_clean["Sales"]
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    tscv = TimeSeriesSplit(n_splits=3)

    elastic_model = make_pipeline(StandardScaler(), ElasticNet(alpha=0.3, l1_ratio=0.3, max_iter=5000, random_state=42))
    ridge_model = make_pipeline(StandardScaler(), Ridge(alpha=3.0))
    huber_model = make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000))
    gb_model = GradientBoostingRegressor(
        n_estimators=60, max_depth=2, learning_rate=0.06, subsample=0.85, random_state=42
    )
    rf_model = RandomForestRegressor(n_estimators=150, max_depth=3, random_state=42)
    et_model = ExtraTreesRegressor(n_estimators=150, max_depth=3, random_state=42)
    ada_model = AdaBoostRegressor(n_estimators=50, learning_rate=0.05, random_state=42)
    ensemble_model = VotingRegressor(
        [("elastic", elastic_model), ("ridge", ridge_model), ("huber", huber_model), ("et", et_model)],
        weights=[0.35, 0.25, 0.20, 0.20],
    )

    candidates = {
        "Hybrid Ensemble (ElasticNet+Ridge+Huber+ET)": ensemble_model,
        "ElasticNet Regression": elastic_model,
        "Ridge Regression": ridge_model,
        "Huber Regressor": huber_model,
        "Extra Trees Regressor": et_model,
        "Random Forest Regressor": rf_model,
        "Gradient Boosting Regressor": gb_model,
        "AdaBoost Regressor": ada_model,
        "Linear Regression": LinearRegression(),
    }

    results: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}
    predictions_map: Dict[str, np.ndarray] = {}

    for name, model in candidates.items():
        # TimeSeriesSplit CV across full clean series
        cv_r2_scores: List[float] = []
        cv_mae_scores: List[float] = []
        for tr_idx, va_idx in tscv.split(X):
            model_cv = pickle.loads(pickle.dumps(model))
            model_cv.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            p_cv = model_cv.predict(X.iloc[va_idx])
            cv_r2_scores.append(float(r2_score(y.iloc[va_idx], p_cv)))
            cv_mae_scores.append(float(mean_absolute_error(y.iloc[va_idx], p_cv)))

        # Chronological holdout fit
        model.fit(X_train, y_train)
        p_test = model.predict(X_test)

        mae = float(mean_absolute_error(y_test, p_test))
        rmse = float(np.sqrt(mean_squared_error(y_test, p_test)))
        r2 = float(r2_score(y_test, p_test))
        mape = _safe_mape(y_test.values, p_test)

        results.append({
            "Model": name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "MAPE": round(mape, 2),
            "R2 Score": round(r2, 4),
            "CV R2 Mean": round(float(np.mean(cv_r2_scores)), 4),
            "CV MAE Mean": round(float(np.mean(cv_mae_scores)), 2),
            "Combined Score": round((r2 + float(np.mean(cv_r2_scores))) / 2.0, 4),
        })
        trained_models[name] = model
        predictions_map[name] = p_test

    results_df = (
        pd.DataFrame(results)
        .sort_values(by=["Combined Score", "MAE"], ascending=[False, True])
        .reset_index(drop=True)
    )
    results_df.to_csv(config.MODEL_EVALUATION_PATH, index=False)

    champion_name = str(results_df.iloc[0]["Model"])
    champion_model = trained_models[champion_name]
    with open(config.BEST_MODEL_PATH, "wb") as f:
        pickle.dump(champion_model, f)

    champion_pred = predictions_map[champion_name]
    residuals = y_test.values - champion_pred
    rel_residual_std = float(np.std(residuals) / np.mean(y_test.values)) if np.mean(y_test.values) else DEFAULT_RESIDUAL_PCT
    rel_residual_std = round(max(0.05, min(0.45, rel_residual_std)), 4)

    pred_df = pd.DataFrame({
        "Month": df_clean["Month"].iloc[split_idx:].astype(str).values,
        "Actual Sales": np.round(y_test.values, 2),
        "Predicted Sales": np.round(champion_pred, 2),
        "Error": np.round(residuals, 2),
    })
    pred_df.to_csv(config.PREDICTION_RESULTS_PATH, index=False)

    # Compute feature importance if available
    feature_importances: List[Dict[str, Any]] = []
    try:
        if hasattr(champion_model, "feature_importances_"):
            imp = champion_model.feature_importances_
        elif hasattr(champion_model, "estimators_"):
            imp_list = [e.feature_importances_ for e in champion_model.estimators_ if hasattr(e, "feature_importances_")]
            imp = np.mean(imp_list, axis=0) if imp_list else None
        else:
            imp = None
        if imp is not None:
            pairs = sorted(zip(sales_features, imp), key=lambda x: x[1], reverse=True)
            feature_importances = [
                {"feature": feat, "importance": round(float(val) * 100, 2)}
                for feat, val in pairs
            ]
    except Exception:
        feature_importances = []

    metadata = {
        "champion_model": f"{champion_name} + Historical Trend Decomposition",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feature_count": len(sales_features),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "metrics": {
            "r2": float(results_df.iloc[0]["R2 Score"]),
            "mae": float(results_df.iloc[0]["MAE"]),
            "rmse": float(results_df.iloc[0]["RMSE"]),
            "mape": float(results_df.iloc[0]["MAPE"]),
            "cv_r2": float(results_df.iloc[0]["CV R2 Mean"]),
            "cv_mae": float(results_df.iloc[0]["CV MAE Mean"]),
        },
        "uncertainty": {
            "relative_residual_std": rel_residual_std,
            "residual_std_usd": round(float(np.std(residuals)), 2),
            "method": "Empirical out-of-sample residual std with horizon scaling",
        },
        "growth_profile": {
            "sales_cagr_pct": round(patterns["sales_cagr"] * 100, 2),
            "orders_cagr_pct": round(patterns["orders_cagr"] * 100, 2),
            "qty_cagr_pct": round(patterns["qty_cagr"] * 100, 2),
        },
        "share_profiles": {
            "category": patterns["category_profile"],
            "region": patterns["region_profile"],
            "segment": patterns["segment_profile"],
        },
        "feature_importances": feature_importances,
        "all_models": results_df.to_dict(orient="records"),
    }

    with open(config.MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Regenerate clean 2018-2027 forecast & daily sales datasets
    generate_future_timeline_dataset(end_year=2027)
    engineer_daily_sales_dataset()

    # Invalidate in-memory cache so the live API serves updated artifacts immediately
    data_store.invalidate_all()

    return metadata


def forecast_future_month(month_number: int, month_name: int) -> Dict[str, Any]:
    """
    Instant cached lookup from pre-generated trend & seasonality forecast dataset,
    enriched with empirical 80% / 95% confidence bounds.
    """
    if not os.path.exists(config.FUTURE_FORECAST_PATH):
        generate_future_timeline_dataset(end_year=2027)

    rel_std = _get_residual_pct()

    df_f = data_store.get_future_forecast()
    match = df_f[df_f["Timeline_Step"] == month_number]
    if not match.empty:
        r = match.iloc[0]
        sales = float(r["Sales"])
        bounds = _confidence_bounds(sales, month_number, rel_std)
        return {
            "sales": sales,
            "profit": float(r["Profit"]),
            "orders": int(r["Orders"]),
            "quantity": int(r["Quantity"]),
            "margin_pct": float(r["Margin_Pct"]),
            "avg_order_value": float(r["Avg_Order_Value"]),
            **bounds,
        }

    if os.path.exists(config.EXTENDED_TIMELINE_PATH):
        df_ext = data_store.get_extended_timeline()
        match_ext = df_ext[df_ext["Timeline_Step"] == month_number]
        if not match_ext.empty:
            r = match_ext.iloc[0]
            sales = float(r["Sales"])
            bounds = _confidence_bounds(sales, month_number, rel_std)
            return {
                "sales": sales,
                "profit": float(r["Profit"]),
                "orders": int(r["Orders"]),
                "quantity": int(r["Quantity"]),
                "margin_pct": float(r["Margin_Pct"]),
                "avg_order_value": float(r["Avg_Order_Value"]),
                **bounds,
            }

    # Dynamic extrapolation past 2027
    last_row = df_f.iloc[-1]
    years_past = max(1, (month_number - 168) // 12 + 1)
    growth_factor = 1.06 ** years_past
    sales = round(float(last_row["Sales"]) * growth_factor, 2)
    bounds = _confidence_bounds(sales, month_number, rel_std)
    return {
        "sales": sales,
        "profit": round(float(last_row["Profit"]) * growth_factor, 2),
        "orders": int(round(int(last_row["Orders"]) * growth_factor)),
        "quantity": int(round(int(last_row["Quantity"]) * growth_factor)),
        "margin_pct": float(last_row["Margin_Pct"]),
        "avg_order_value": float(last_row["Avg_Order_Value"]),
        **bounds,
    }


def forecast_breakdown(year: int = 2019, month_name: int | None = None) -> Dict[str, Any]:
    """Break down forecasted Sales & Profit by Category, Region, and Segment."""
    meta = data_store.get_model_metadata()
    profiles = meta.get("share_profiles", {})
    base_year = 2017
    base_step = 48

    if month_name is not None:
        step = base_step + ((year - base_year - 1) * 12) + month_name
        fc = forecast_future_month(step, month_name)
        total_sales = fc["sales"]
        total_profit = fc["profit"]
        label = f"{MONTH_FULL[month_name - 1]} {year}"
    else:
        rows = [
            forecast_future_month(base_step + ((year - base_year - 1) * 12) + m, m)
            for m in range(1, 13)
        ]
        total_sales = round(sum(r["sales"] for r in rows), 2)
        total_profit = round(sum(r["profit"] for r in rows), 2)
        label = f"Full Year {year}"

    def _split(group_key: str) -> List[Dict[str, Any]]:
        group_profile = profiles.get(group_key, {})
        items = []
        for name, cfg in group_profile.items():
            share = float(cfg["share"])
            margin = float(cfg["margin_pct"])
            est_sales = round(total_sales * share, 2)
            est_profit = round(est_sales * (margin / 100.0), 2)
            items.append({
                "name": name,
                "share_pct": round(share * 100, 1),
                "sales": est_sales,
                "profit": est_profit,
                "margin_pct": margin,
            })
        items.sort(key=lambda x: x["sales"], reverse=True)
        return items

    return {
        "period": label,
        "year": year,
        "month": month_name,
        "total_sales": round(total_sales, 2),
        "total_profit": round(total_profit, 2),
        "by_category": _split("category"),
        "by_region": _split("region"),
        "by_segment": _split("segment"),
    }


if __name__ == "__main__":
    meta = train_pipeline()
    print("\n=== MODEL BENCHMARK COMPLETE ===")
    print(f"Champion: {meta['champion_model']}")
    print(f"Holdout R²: {meta['metrics']['r2']} | MAE: ${meta['metrics']['mae']:,.2f} | RMSE: ${meta['metrics']['rmse']:,.2f} | MAPE: {meta['metrics']['mape']}%")
    print(f"CV R² Mean: {meta['metrics']['cv_r2']} | CV MAE Mean: ${meta['metrics']['cv_mae']:,.2f}")
