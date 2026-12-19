"""
Sales Analysis & Prediction System - Enterprise FastAPI Backend Server (v3.0)

Features:
- Thread-safe mtime-cached DataStore (eliminates repeated CSV disk reads)
- GZip response compression for fast dashboard & dataset delivery
- Dynamic cross-filtering (region, category, sub_category, segment, year, state)
- Full ML Forecast Search with empirical 80% / 95% confidence bounds
- Enterprise Analytics: Sub-Categories, Segments, States & Shipping,
  Customer RFM Segmentation, Discount Elasticity & Loss Products,
  Z-Score Anomaly Detection, Auto-Generated Insights, and What-If Simulator
"""

import os
import re
import sys
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)

for p in [SRC_DIR, BASE_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src import analytics_engine, config, data_store
    from src.advanced_model_training import (
        engineer_daily_sales_dataset,
        forecast_breakdown,
        forecast_future_month,
        generate_future_timeline_dataset,
        train_pipeline,
    )
except ImportError:
    import analytics_engine
    import config
    import data_store
    from advanced_model_training import (
        engineer_daily_sales_dataset,
        forecast_breakdown,
        forecast_future_month,
        generate_future_timeline_dataset,
        train_pipeline,
    )

app = FastAPI(
    title="Sales Analysis & AI Forecasting API",
    description="Enterprise REST API for commercial retail analytics, RFM segmentation, anomaly detection, what-if simulation, and AI forecasting.",
    version="3.0.0",
)

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(config.FRONTEND_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------------------------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------------------------
class PredictionRequest(BaseModel):
    month_number: int = Field(default=49, description="Continuous chronological month index (49 = Jan 2018)")
    month_name: int = Field(default=1, ge=1, le=12, description="Calendar month (1 = Jan, 12 = Dec)")
    year: int = Field(default=2018, description="Target fiscal year")


class PredictionResponse(BaseModel):
    month_number: int
    month_name: int
    year: int
    predicted_sales: float
    formatted_sales: str
    predicted_profit: float
    formatted_profit: str
    predicted_orders: int
    predicted_quantity: int
    margin_pct: float
    avg_order_value: float
    seasonal_factor: str
    ci80_lower: Optional[float] = None
    ci80_upper: Optional[float] = None
    ci95_lower: Optional[float] = None
    ci95_upper: Optional[float] = None


class SimulationRequest(BaseModel):
    target_year: int = Field(default=2019, ge=2018, le=2027)
    growth_rate_pct: float = Field(default=12.0, ge=-20.0, le=60.0)
    discount_delta_pct: float = Field(default=0.0, ge=-20.0, le=30.0)
    q4_boost_pct: float = Field(default=0.0, ge=-30.0, le=60.0)
    margin_shift_pct: float = Field(default=0.0, ge=-15.0, le=20.0)


class BreakdownRequest(BaseModel):
    year: int = Field(default=2019, ge=2018, le=2030)
    month_name: Optional[int] = Field(default=None, ge=1, le=12)


# ---------------------------------------------------------------------------
# Helper: Filtered Dataset
# ---------------------------------------------------------------------------
def _get_filtered_df(
    region: Optional[str] = None,
    category: Optional[str] = None,
    sub_category: Optional[str] = None,
    segment: Optional[str] = None,
    state: Optional[str] = None,
    year: Optional[int] = None,
) -> pd.DataFrame:
    try:
        df = data_store.get_cleaned_sales()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Cleaned dataset not found. Run pipeline first.")
    return data_store.filter_sales(
        df,
        region=region,
        category=category,
        sub_category=sub_category,
        segment=segment,
        state=state,
        year=year,
    )


# ---------------------------------------------------------------------------
# Frontend & System Endpoints
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, tags=["Frontend"])
def serve_dashboard():
    if not os.path.exists(config.FRONTEND_HTML):
        raise HTTPException(status_code=404, detail="Frontend dashboard template not found.")
    with open(config.FRONTEND_HTML, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "version": "3.0.0",
        "service": "Sales Analysis & AI Forecasting API",
        "cache": data_store.get_cache_stats(),
    }


@app.get("/api/filters", tags=["Analytics"])
def get_filters() -> Dict[str, Any]:
    return analytics_engine.get_filter_options()


# ---------------------------------------------------------------------------
# Core Analytics Endpoints (Now Cached & Cross-Filterable)
# ---------------------------------------------------------------------------
@app.get("/api/overview", tags=["Analytics"])
def get_overview(
    region: Optional[str] = None,
    category: Optional[str] = None,
    segment: Optional[str] = None,
    year: Optional[int] = None,
) -> Dict[str, Any]:
    df = _get_filtered_df(region=region, category=category, segment=segment, year=year)
    if df.empty:
        return {
            "total_sales": 0.0,
            "total_profit": 0.0,
            "profit_margin_pct": 0.0,
            "total_orders": 0,
            "total_quantity": 0,
            "total_customers": 0,
            "avg_order_value": 0.0,
            "avg_discount_pct": 0.0,
            "avg_ship_days": 0.0,
            "top_region": {"name": "-", "sales": 0.0},
            "top_category": {"name": "-", "sales": 0.0},
        }

    total_sales = float(df["Sales"].sum())
    total_profit = float(df["Profit"].sum())
    total_orders = int(df["Order ID"].nunique())
    margin = round((total_profit / total_sales) * 100, 2) if total_sales else 0.0

    region_agg = df.groupby("Region")["Sales"].sum()
    cat_agg = df.groupby("Category")["Sales"].sum()

    return {
        "total_sales": round(total_sales, 2),
        "total_profit": round(total_profit, 2),
        "profit_margin_pct": margin,
        "total_orders": total_orders,
        "total_quantity": int(df["Quantity"].sum()),
        "total_customers": int(df["Customer ID"].nunique()),
        "avg_order_value": round(total_sales / total_orders, 2) if total_orders else 0.0,
        "avg_discount_pct": round(float(df["Discount"].mean() * 100), 1),
        "avg_ship_days": round(float(df["Ship_Days"].mean()), 2),
        "top_region": {"name": str(region_agg.idxmax()), "sales": round(float(region_agg.max()), 2)},
        "top_category": {"name": str(cat_agg.idxmax()), "sales": round(float(cat_agg.max()), 2)},
    }


@app.get("/api/analytics/monthly", tags=["Analytics"])
def get_monthly_trend(
    region: Optional[str] = None,
    category: Optional[str] = None,
    segment: Optional[str] = None,
    year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    df = _get_filtered_df(region=region, category=category, segment=segment, year=year)
    if df.empty:
        return []

    monthly = (
        df.groupby("Month", as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            quantity=("Quantity", "sum"),
            orders=("Order ID", "nunique"),
        )
        .sort_values("Month")
    )
    monthly["sales"] = monthly["sales"].round(2)
    monthly["profit"] = monthly["profit"].round(2)
    monthly["margin_pct"] = np.where(monthly["sales"] != 0, (monthly["profit"] / monthly["sales"] * 100).round(2), 0.0)
    monthly = monthly.rename(columns={"Month": "month"})
    return monthly[["month", "sales", "profit", "orders", "quantity", "margin_pct"]].to_dict(orient="records")


@app.get("/api/analytics/extended-timeline", tags=["Analytics"])
def get_extended_timeline() -> List[Dict[str, Any]]:
    if not os.path.exists(config.EXTENDED_TIMELINE_PATH):
        generate_future_timeline_dataset(2027)
        data_store.invalidate_all()
    df = data_store.get_extended_timeline()
    return df.to_dict(orient="records")


@app.get("/api/analytics/daily", tags=["Analytics"])
def get_daily_analytics(year: Optional[int] = None, month: Optional[int] = None, limit: int = 1500) -> Dict[str, Any]:
    if not os.path.exists(config.DAILY_SALES_PATH):
        engineer_daily_sales_dataset()
        data_store.invalidate_all()

    df = data_store.get_daily_sales()

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_group = df.groupby("Day_Name").agg({
        "Sales": ["sum", "mean"],
        "Profit": ["sum", "mean"],
        "Orders": ["sum", "mean"],
        "Quantity": ["sum", "mean"],
    })
    dow_list = [
        {
            "day": d,
            "total_sales": round(float(dow_group.loc[d, ("Sales", "sum")]), 2),
            "avg_sales": round(float(dow_group.loc[d, ("Sales", "mean")]), 2),
            "total_profit": round(float(dow_group.loc[d, ("Profit", "sum")]), 2),
            "total_orders": int(dow_group.loc[d, ("Orders", "sum")]),
            "avg_orders": round(float(dow_group.loc[d, ("Orders", "mean")]), 1),
            "total_quantity": int(dow_group.loc[d, ("Quantity", "sum")]),
        }
        for d in day_order
        if d in dow_group.index
    ]

    filtered = df
    if year:
        filtered = filtered[filtered["Year"] == year]
    if month:
        filtered = filtered[filtered["Month"] == month]

    total_sales = float(filtered["Sales"].sum())
    total_profit = float(filtered["Profit"].sum())
    total_orders = int(filtered["Orders"].sum())
    total_days = len(filtered)

    peak_row = filtered.loc[filtered["Sales"].idxmax()] if not filtered.empty else None
    peak_day = (
        {
            "date": str(peak_row["Date"]),
            "day_name": str(peak_row["Day_Name"]),
            "sales": float(peak_row["Sales"]),
            "profit": float(peak_row["Profit"]),
            "orders": int(peak_row["Orders"]),
        }
        if peak_row is not None
        else None
    )

    return {
        "summary": {
            "total_days": total_days,
            "total_sales": round(total_sales, 2),
            "total_profit": round(total_profit, 2),
            "avg_daily_sales": round(total_sales / total_days, 2) if total_days > 0 else 0.0,
            "avg_daily_profit": round(total_profit / total_days, 2) if total_days > 0 else 0.0,
            "avg_daily_orders": round(total_orders / total_days, 1) if total_days > 0 else 0.0,
            "margin_pct": round((total_profit / total_sales * 100), 2) if total_sales > 0 else 0.0,
            "peak_day": peak_day,
        },
        "day_of_week": dow_list,
        "records": filtered.head(limit).to_dict(orient="records"),
    }


@app.get("/api/analytics/region", tags=["Analytics"])
def get_region_analytics(
    category: Optional[str] = None,
    segment: Optional[str] = None,
    year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    df = _get_filtered_df(category=category, segment=segment, year=year)
    if df.empty:
        return []
    region_df = df.groupby("Region", as_index=False).agg(sales=("Sales", "sum"), profit=("Profit", "sum"))
    region_df["sales"] = region_df["sales"].round(2)
    region_df["profit"] = region_df["profit"].round(2)
    region_df["margin"] = np.where(region_df["sales"] != 0, (region_df["profit"] / region_df["sales"] * 100).round(2), 0.0)
    region_df = region_df.rename(columns={"Region": "region"}).sort_values("sales", ascending=False)
    return region_df[["region", "sales", "profit", "margin"]].to_dict(orient="records")


@app.get("/api/analytics/category", tags=["Analytics"])
def get_category_analytics(
    region: Optional[str] = None,
    segment: Optional[str] = None,
    year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    df = _get_filtered_df(region=region, segment=segment, year=year)
    if df.empty:
        return []
    cat_df = df.groupby("Category", as_index=False).agg(
        sales=("Sales", "sum"),
        profit=("Profit", "sum"),
        quantity=("Quantity", "sum"),
    )
    cat_df["sales"] = cat_df["sales"].round(2)
    cat_df["profit"] = cat_df["profit"].round(2)
    cat_df["quantity"] = cat_df["quantity"].astype(int)
    cat_df["margin_pct"] = np.where(cat_df["sales"] != 0, (cat_df["profit"] / cat_df["sales"] * 100).round(2), 0.0)
    cat_df = cat_df.rename(columns={"Category": "category"}).sort_values("sales", ascending=False)
    return cat_df[["category", "sales", "profit", "quantity", "margin_pct"]].to_dict(orient="records")


# ---------------------------------------------------------------------------
# New Enterprise Analytics Suites
# ---------------------------------------------------------------------------
@app.get("/api/analytics/subcategories", tags=["Enterprise Analytics"])
def get_subcategories(
    region: Optional[str] = None,
    category: Optional[str] = None,
    segment: Optional[str] = None,
    year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    df = _get_filtered_df(region=region, category=category, segment=segment, year=year)
    return analytics_engine.get_subcategory_analytics(df)


@app.get("/api/analytics/segments", tags=["Enterprise Analytics"])
def get_segments(
    region: Optional[str] = None,
    category: Optional[str] = None,
    year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    df = _get_filtered_df(region=region, category=category, year=year)
    return analytics_engine.get_segment_analytics(df)


@app.get("/api/analytics/states", tags=["Enterprise Analytics"])
def get_states_shipping(
    region: Optional[str] = None,
    category: Optional[str] = None,
    year: Optional[int] = None,
    top_n: int = Query(default=10, ge=5, le=50),
) -> Dict[str, Any]:
    df = _get_filtered_df(region=region, category=category, year=year)
    return analytics_engine.get_states_and_shipping(df, top_n=top_n)


@app.get("/api/analytics/customers", tags=["Enterprise Analytics"])
def get_customers_rfm(
    region: Optional[str] = None,
    segment: Optional[str] = None,
    top_n: int = Query(default=20, ge=5, le=100),
) -> Dict[str, Any]:
    df = _get_filtered_df(region=region, segment=segment)
    return analytics_engine.get_customer_rfm_analytics(df, top_n=top_n)


@app.get("/api/analytics/discounts", tags=["Enterprise Analytics"])
def get_discounts(
    region: Optional[str] = None,
    category: Optional[str] = None,
    year: Optional[int] = None,
) -> Dict[str, Any]:
    df = _get_filtered_df(region=region, category=category, year=year)
    return analytics_engine.get_discount_analytics(df)


@app.get("/api/analytics/anomalies", tags=["Enterprise Analytics"])
def get_anomalies(z_threshold: float = Query(default=2.0, ge=1.2, le=4.0)) -> Dict[str, Any]:
    return analytics_engine.detect_anomalies(z_threshold=z_threshold)


@app.get("/api/analytics/insights", tags=["Enterprise Analytics"])
def get_insights(
    region: Optional[str] = None,
    category: Optional[str] = None,
    segment: Optional[str] = None,
    year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    df = _get_filtered_df(region=region, category=category, segment=segment, year=year)
    return analytics_engine.generate_auto_insights(df)


@app.post("/api/simulate", tags=["Enterprise Analytics"])
def run_simulation(req: SimulationRequest) -> Dict[str, Any]:
    return analytics_engine.simulate_scenario(
        target_year=req.target_year,
        growth_rate_pct=req.growth_rate_pct,
        discount_delta_pct=req.discount_delta_pct,
        q4_boost_pct=req.q4_boost_pct,
        margin_shift_pct=req.margin_shift_pct,
    )


@app.post("/api/forecast/breakdown", tags=["Machine Learning"])
def get_forecast_breakdown(req: BreakdownRequest) -> Dict[str, Any]:
    return forecast_breakdown(year=req.year, month_name=req.month_name)


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
@app.get("/api/download/future-forecast", tags=["Datasets"])
def download_future_forecast():
    if not os.path.exists(config.FUTURE_FORECAST_PATH):
        generate_future_timeline_dataset(2027)
    return FileResponse(path=config.FUTURE_FORECAST_PATH, filename="future_forecast_2018_2027.csv", media_type="text/csv")


@app.get("/api/download/extended-timeline", tags=["Datasets"])
def download_extended_timeline():
    if not os.path.exists(config.EXTENDED_TIMELINE_PATH):
        generate_future_timeline_dataset(2027)
    return FileResponse(path=config.EXTENDED_TIMELINE_PATH, filename="extended_sales_timeline_2014_2027.csv", media_type="text/csv")


@app.get("/api/download/daily-sales", tags=["Datasets"])
def download_daily_sales():
    if not os.path.exists(config.DAILY_SALES_PATH):
        engineer_daily_sales_dataset()
    return FileResponse(path=config.DAILY_SALES_PATH, filename="daily_sales.csv", media_type="text/csv")


@app.get("/api/download/customer-rfm", tags=["Datasets"])
def download_customer_rfm():
    path = analytics_engine.export_rfm_report()
    return FileResponse(path=path, filename="customer_rfm_segments.csv", media_type="text/csv")


@app.get("/api/download/model-evaluation", tags=["Datasets"])
def download_model_evaluation():
    if not os.path.exists(config.MODEL_EVALUATION_PATH):
        train_pipeline()
    return FileResponse(path=config.MODEL_EVALUATION_PATH, filename="model_evaluation.csv", media_type="text/csv")


# ---------------------------------------------------------------------------
# Machine Learning & Forecast Search Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/analytics/comparison", tags=["Analytics"])
def get_comparison() -> List[Dict[str, Any]]:
    if not os.path.exists(config.PREDICTION_RESULTS_PATH):
        train_pipeline()
    df = data_store.get_prediction_results()
    out = pd.DataFrame({
        "actual": df["Actual Sales"].round(2),
        "predicted": df["Predicted Sales"].round(2),
    })
    if "Month" in df.columns:
        out["month"] = df["Month"].astype(str)
    return out.to_dict(orient="records")


@app.get("/api/analytics/models", tags=["Machine Learning"])
def get_model_leaderboard() -> Dict[str, Any]:
    if not os.path.exists(config.MODEL_METADATA_PATH):
        train_pipeline()
    return data_store.get_model_metadata()


@app.post("/api/predict", response_model=PredictionResponse, tags=["Machine Learning"])
def predict_sales(req: PredictionRequest):
    try:
        data = forecast_future_month(req.month_number, req.month_name)
        seasonal_tag = (
            "High (Q4 Surge)" if req.month_name >= 10
            else ("Medium (Spring/Summer)" if req.month_name in [3, 9] else "Standard")
        )
        return PredictionResponse(
            month_number=req.month_number,
            month_name=req.month_name,
            year=req.year,
            predicted_sales=data["sales"],
            formatted_sales=f"${data['sales']:,.2f}",
            predicted_profit=data["profit"],
            formatted_profit=f"${data['profit']:,.2f}",
            predicted_orders=data["orders"],
            predicted_quantity=data["quantity"],
            margin_pct=data["margin_pct"],
            avg_order_value=data["avg_order_value"],
            seasonal_factor=seasonal_tag,
            ci80_lower=data.get("ci80_lower"),
            ci80_upper=data.get("ci80_upper"),
            ci95_lower=data.get("ci95_lower"),
            ci95_upper=data.get("ci95_upper"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


MONTH_LOOKUP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
MONTH_FULL = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


@app.get("/api/search-predict", tags=["Machine Learning"])
def search_predict(q: str):
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Query string 'q' cannot be empty.")

    clean_q = q.lower().strip()
    year_match = re.search(r"\b(20\d\d)\b", clean_q)
    year = int(year_match.group(1)) if year_match else 2018

    q_match = re.search(r"\bq([1-4])\b", clean_q)
    quarter = int(q_match.group(1)) if q_match else None

    step_match = re.search(r"\b(?:month|step|m)\s*(\d{2,3})\b", clean_q)
    direct_step = int(step_match.group(1)) if step_match else None
    if not direct_step and clean_q.isdigit() and 49 <= int(clean_q) <= 200:
        direct_step = int(clean_q)

    found_month = None
    for name, num in MONTH_LOOKUP.items():
        if re.search(r"\b" + name + r"\b", clean_q):
            found_month = num
            break

    base_year = 2017
    base_step = 48

    def _single_response(step: int, m_num: int, yr: int, title: str):
        data = forecast_future_month(step, m_num)
        seasonal = (
            "High (Q4 Holiday Surge)" if m_num >= 10
            else ("Medium (Spring/Summer)" if m_num in [3, 9] else "Standard")
        )
        return {
            "query": q,
            "type": "single",
            "title": title,
            "predicted_sales": data["sales"],
            "formatted_sales": f"${data['sales']:,.2f}",
            "predicted_profit": data["profit"],
            "formatted_profit": f"${data['profit']:,.2f}",
            "predicted_orders": data["orders"],
            "predicted_quantity": data["quantity"],
            "margin_pct": data["margin_pct"],
            "avg_order_value": data["avg_order_value"],
            "confidence_lower": data["ci80_lower"],
            "confidence_upper": data["ci80_upper"],
            "ci95_lower": data["ci95_lower"],
            "ci95_upper": data["ci95_upper"],
            "seasonal_factor": seasonal,
        }

    if direct_step:
        steps_from_base = direct_step - base_step
        calc_year = base_year + ((steps_from_base - 1) // 12) + 1
        calc_month = ((direct_step - 1) % 12) + 1
        return _single_response(direct_step, calc_month, calc_year, f"{MONTH_FULL[calc_month - 1]} {calc_year} (Month {direct_step})")

    if quarter:
        q_months = {1: [1, 2, 3], 2: [4, 5, 6], 3: [7, 8, 9], 4: [10, 11, 12]}[quarter]
        results = []
        for m in q_months:
            step = base_step + ((year - base_year - 1) * 12) + m
            data = forecast_future_month(step, m)
            results.append({
                "month": MONTH_FULL[m - 1],
                "month_num": m,
                "year": year,
                "step": step,
                "sales": data["sales"],
                "profit": data["profit"],
                "orders": data["orders"],
                "quantity": data["quantity"],
                "margin_pct": data["margin_pct"],
                "formatted_sales": f"${data['sales']:,.2f}",
                "formatted_profit": f"${data['profit']:,.2f}",
            })
        total_sales = round(sum(r["sales"] for r in results), 2)
        total_profit = round(sum(r["profit"] for r in results), 2)
        return {
            "query": q,
            "type": "quarter",
            "title": f"Quarter {quarter} (Q{quarter}) {year} Commercial Forecast",
            "total_sales": total_sales,
            "formatted_total": f"${total_sales:,.2f}",
            "total_profit": total_profit,
            "formatted_profit": f"${total_profit:,.2f}",
            "total_orders": sum(r["orders"] for r in results),
            "total_quantity": sum(r["quantity"] for r in results),
            "avg_margin_pct": round((total_profit / total_sales * 100), 2) if total_sales > 0 else 12.5,
            "seasonal_factor": "Peak Holiday Quarter" if quarter == 4 else "Regular Operating Quarter",
            "details": results,
        }

    if found_month:
        target_step = base_step + ((year - base_year - 1) * 12) + found_month
        return _single_response(target_step, found_month, year, f"{MONTH_FULL[found_month - 1]} {year} Commercial Forecast (Month {target_step})")

    if year_match or clean_q in ["future", "forecast", "next year", "upcoming"]:
        target_year = year if year_match else 2018
        results = []
        for m in range(1, 13):
            step = base_step + ((target_year - base_year - 1) * 12) + m
            data = forecast_future_month(step, m)
            results.append({
                "month": MONTH_FULL[m - 1],
                "month_num": m,
                "year": target_year,
                "step": step,
                "sales": data["sales"],
                "profit": data["profit"],
                "orders": data["orders"],
                "quantity": data["quantity"],
                "margin_pct": data["margin_pct"],
                "formatted_sales": f"${data['sales']:,.2f}",
                "formatted_profit": f"${data['profit']:,.2f}",
            })
        total_sales = round(sum(r["sales"] for r in results), 2)
        total_profit = round(sum(r["profit"] for r in results), 2)
        peak_month = max(results, key=lambda x: x["sales"])
        return {
            "query": q,
            "type": "year",
            "title": f"Full Year {target_year} Commercial Forecast",
            "total_sales": total_sales,
            "formatted_total": f"${total_sales:,.2f}",
            "total_profit": total_profit,
            "formatted_profit": f"${total_profit:,.2f}",
            "total_orders": sum(r["orders"] for r in results),
            "total_quantity": sum(r["quantity"] for r in results),
            "avg_margin_pct": round((total_profit / total_sales * 100), 2) if total_sales > 0 else 12.5,
            "average_monthly": round(total_sales / 12, 2),
            "peak_month": f"{peak_month['month']} (${peak_month['sales']:,.2f})",
            "details": results,
        }

    return {
        "query": q,
        "type": "message",
        "title": f"Search Results for '{q}'",
        "message": "Try searching queries like 'Nov 2018', 'Q4 2018', '2019', 'December', or 'Month 50'.",
    }


@app.post("/api/train", tags=["Machine Learning"])
def retrain_models() -> Dict[str, Any]:
    try:
        metadata = train_pipeline()
        return {
            "status": "success",
            "message": "Models retrained successfully (8-model benchmark + TimeSeriesSplit CV)",
            "champion_model": metadata["champion_model"],
            "metrics": metadata["metrics"],
            "trained_at": metadata["trained_at"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
