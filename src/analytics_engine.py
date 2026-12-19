"""
Sales Analysis & Prediction System - Enterprise Analytics Engine

Vectorized modules for:
1. Sub-Category & Segment Performance
2. State Geography & Shipping Mode Efficiency
3. Customer RFM Segmentation & Top VIP Customers
4. Discount Elasticity & Loss-Making Products
5. Statistical Anomaly Detection (Z-score spikes & dips)
6. Auto-Generated Executive Insights
7. Interactive What-If Scenario Simulation
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

try:
    from src import config, data_store
except ImportError:
    import config
    import data_store


def _safe_margin(profit: pd.Series, sales: pd.Series) -> pd.Series:
    return np.where(sales != 0, (profit / sales) * 100.0, 0.0)


def get_filter_options() -> Dict[str, Any]:
    df = data_store.get_cleaned_sales()
    return {
        "regions": sorted(df["Region"].dropna().unique().tolist()),
        "categories": sorted(df["Category"].dropna().unique().tolist()),
        "sub_categories": sorted(df["Sub-Category"].dropna().unique().tolist()),
        "segments": sorted(df["Segment"].dropna().unique().tolist()),
        "years": sorted(int(y) for y in df["Year"].dropna().unique().tolist()),
        "states": sorted(df["State"].dropna().unique().tolist()),
    }


def get_subcategory_analytics(df: pd.DataFrame) -> List[Dict[str, Any]]:
    grp = (
        df.groupby(["Category", "Sub-Category"], as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            quantity=("Quantity", "sum"),
            orders=("Order ID", "nunique"),
            avg_discount=("Discount", "mean"),
            loss_orders=("Is_Loss", "sum"),
        )
    )
    grp["margin_pct"] = _safe_margin(grp["profit"], grp["sales"]).round(2)
    grp["sales"] = grp["sales"].round(2)
    grp["profit"] = grp["profit"].round(2)
    grp["avg_discount_pct"] = (grp["avg_discount"] * 100).round(1)
    grp["loss_orders"] = grp["loss_orders"].astype(int)
    grp["orders"] = grp["orders"].astype(int)
    grp["quantity"] = grp["quantity"].astype(int)
    grp = grp.sort_values("sales", ascending=False)
    grp = grp.rename(columns={"Category": "category", "Sub-Category": "sub_category"})
    return grp[["category", "sub_category", "sales", "profit", "margin_pct", "quantity", "orders", "avg_discount_pct", "loss_orders"]].to_dict(orient="records")


def get_segment_analytics(df: pd.DataFrame) -> List[Dict[str, Any]]:
    total_sales = float(df["Sales"].sum()) or 1.0
    grp = (
        df.groupby("Segment", as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            orders=("Order ID", "nunique"),
            customers=("Customer ID", "nunique"),
            quantity=("Quantity", "sum"),
            avg_discount=("Discount", "mean"),
        )
    )
    grp["sales"] = grp["sales"].round(2)
    grp["profit"] = grp["profit"].round(2)
    grp["margin_pct"] = _safe_margin(grp["profit"], grp["sales"]).round(2)
    grp["sales_share_pct"] = ((grp["sales"] / total_sales) * 100).round(2)
    grp["aov"] = np.where(grp["orders"] > 0, (grp["sales"] / grp["orders"]).round(2), 0.0)
    grp["avg_discount_pct"] = (grp["avg_discount"] * 100).round(1)
    grp = grp.sort_values("sales", ascending=False).rename(columns={"Segment": "segment"})
    return grp[["segment", "sales", "profit", "margin_pct", "sales_share_pct", "orders", "customers", "quantity", "aov", "avg_discount_pct"]].to_dict(orient="records")


def get_states_and_shipping(df: pd.DataFrame, top_n: int = 12) -> Dict[str, Any]:
    states = (
        df.groupby(["State", "Region"], as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            orders=("Order ID", "nunique"),
            avg_discount=("Discount", "mean"),
        )
    )
    states["sales"] = states["sales"].round(2)
    states["profit"] = states["profit"].round(2)
    states["margin_pct"] = _safe_margin(states["profit"], states["sales"]).round(2)
    states["avg_discount_pct"] = (states["avg_discount"] * 100).round(1)
    states = states.rename(columns={"State": "state", "Region": "region"})
    cols = ["state", "region", "sales", "profit", "margin_pct", "orders", "avg_discount_pct"]

    top_states = states.sort_values("sales", ascending=False).head(top_n)[cols].to_dict(orient="records")
    bottom_states = states.sort_values("profit", ascending=True).head(top_n)[cols].to_dict(orient="records")

    ship = (
        df.groupby("Ship Mode", as_index=False)
        .agg(
            orders=("Order ID", "nunique"),
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            avg_ship_days=("Ship_Days", "mean"),
        )
    )
    ship["sales"] = ship["sales"].round(2)
    ship["profit"] = ship["profit"].round(2)
    ship["margin_pct"] = _safe_margin(ship["profit"], ship["sales"]).round(2)
    ship["avg_ship_days"] = ship["avg_ship_days"].round(2)
    ship = ship.sort_values("orders", ascending=False).rename(columns={"Ship Mode": "ship_mode"})

    return {
        "top_states": top_states,
        "bottom_profit_states": bottom_states,
        "shipping_modes": ship[["ship_mode", "orders", "sales", "profit", "margin_pct", "avg_ship_days"]].to_dict(orient="records"),
    }


def compute_rfm_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    snapshot = df["Order Date"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby(["Customer ID", "Customer Name", "Segment"], as_index=False)
        .agg(
            last_order=("Order Date", "max"),
            frequency=("Order ID", "nunique"),
            monetary=("Sales", "sum"),
            profit=("Profit", "sum"),
            quantity=("Quantity", "sum"),
        )
    )
    rfm["recency_days"] = (snapshot - rfm["last_order"]).dt.days.astype(int)
    rfm["monetary"] = rfm["monetary"].round(2)
    rfm["profit"] = rfm["profit"].round(2)
    rfm["margin_pct"] = _safe_margin(rfm["profit"], rfm["monetary"]).round(2)

    # Quantile scoring (handle ties safely via rank)
    rfm["r_score"] = pd.qcut(rfm["recency_days"].rank(method="first"), 4, labels=[4, 3, 2, 1]).astype(int)
    rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

    conditions = [
        (rfm["r_score"] >= 3) & (rfm["f_score"] >= 3) & (rfm["m_score"] >= 3),
        (rfm["f_score"] >= 3) & (rfm["m_score"] >= 3),
        (rfm["r_score"] >= 3) & (rfm["rfm_score"] >= 7),
        (rfm["r_score"] <= 2) & (rfm["f_score"] >= 2),
        (rfm["r_score"] == 1) & (rfm["f_score"] == 1),
    ]
    labels = ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Hibernating"]
    rfm["rfm_segment"] = np.select(conditions, labels, default="Needs Attention")
    rfm["last_order"] = rfm["last_order"].dt.strftime("%Y-%m-%d")
    return rfm.sort_values("monetary", ascending=False).reset_index(drop=True)


def get_customer_rfm_analytics(df: pd.DataFrame, top_n: int = 20) -> Dict[str, Any]:
    rfm = compute_rfm_dataframe(df)
    if rfm.empty:
        return {"total_customers": 0, "segments": [], "top_customers": []}

    seg_summary = (
        rfm.groupby("rfm_segment", as_index=False)
        .agg(
            customers=("Customer ID", "count"),
            revenue=("monetary", "sum"),
            profit=("profit", "sum"),
            avg_recency=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
        )
    )
    seg_summary["revenue"] = seg_summary["revenue"].round(2)
    seg_summary["profit"] = seg_summary["profit"].round(2)
    seg_summary["avg_recency"] = seg_summary["avg_recency"].round(1)
    seg_summary["avg_frequency"] = seg_summary["avg_frequency"].round(1)
    seg_summary["share_pct"] = ((seg_summary["customers"] / len(rfm)) * 100).round(1)
    seg_summary = seg_summary.sort_values("revenue", ascending=False)

    top_df = rfm.head(top_n).rename(columns={
        "Customer ID": "customer_id",
        "Customer Name": "customer_name",
        "Segment": "segment",
    })
    top_cols = [
        "customer_id", "customer_name", "segment", "rfm_segment",
        "recency_days", "frequency", "monetary", "profit", "margin_pct", "rfm_score", "last_order",
    ]
    return {
        "total_customers": int(len(rfm)),
        "avg_ltv": round(float(rfm["monetary"].mean()), 2),
        "avg_orders_per_customer": round(float(rfm["frequency"].mean()), 2),
        "segments": seg_summary.to_dict(orient="records"),
        "top_customers": top_df[top_cols].to_dict(orient="records"),
    }


def get_discount_analytics(df: pd.DataFrame) -> Dict[str, Any]:
    bins = [-0.01, 0.0, 0.10, 0.20, 0.30, 0.40, 1.0]
    labels = ["0% (No Discount)", "1–10%", "11–20%", "21–30%", "31–40%", "> 40%"]
    tmp = df.copy()
    tmp["band"] = pd.cut(tmp["Discount"], bins=bins, labels=labels)

    bands = (
        tmp.groupby("band", observed=False, as_index=False)
        .agg(
            orders=("Order ID", "nunique"),
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            avg_profit=("Profit", "mean"),
            loss_lines=("Is_Loss", "sum"),
            total_lines=("Row ID", "count"),
        )
    )
    bands["sales"] = bands["sales"].round(2)
    bands["profit"] = bands["profit"].round(2)
    bands["avg_profit"] = bands["avg_profit"].round(2)
    bands["margin_pct"] = _safe_margin(bands["profit"], bands["sales"]).round(2)
    bands["loss_rate_pct"] = np.where(
        bands["total_lines"] > 0,
        (bands["loss_lines"] / bands["total_lines"] * 100).round(1),
        0.0,
    )
    bands["band"] = bands["band"].astype(str)

    # Top loss-making products
    losses = (
        df.groupby(["Product Name", "Category", "Sub-Category"], as_index=False)
        .agg(
            sales=("Sales", "sum"),
            profit=("Profit", "sum"),
            quantity=("Quantity", "sum"),
            avg_discount=("Discount", "mean"),
        )
        .sort_values("profit", ascending=True)
        .head(10)
    )
    losses["sales"] = losses["sales"].round(2)
    losses["profit"] = losses["profit"].round(2)
    losses["avg_discount_pct"] = (losses["avg_discount"] * 100).round(1)
    losses = losses.rename(columns={
        "Product Name": "product_name",
        "Category": "category",
        "Sub-Category": "sub_category",
    })

    loss_total = float(df.loc[df["Profit"] < 0, "Profit"].sum())
    loss_order_count = int(df.loc[df["Profit"] < 0, "Order ID"].nunique())

    return {
        "total_loss_amount": round(loss_total, 2),
        "loss_orders": loss_order_count,
        "loss_lines_pct": round(float(df["Is_Loss"].mean() * 100), 2) if len(df) else 0.0,
        "bands": bands[["band", "orders", "sales", "profit", "avg_profit", "margin_pct", "loss_rate_pct"]].to_dict(orient="records"),
        "top_loss_products": losses[["product_name", "category", "sub_category", "sales", "profit", "quantity", "avg_discount_pct"]].to_dict(orient="records"),
    }


def detect_anomalies(z_threshold: float = 2.0) -> Dict[str, Any]:
    """Z-score anomaly detection on daily and monthly sales/profit series."""
    daily = data_store.get_daily_sales().copy()
    monthly = data_store.get_monthly_sales().copy()

    def _flag(df: pd.DataFrame, date_col: str) -> List[Dict[str, Any]]:
        mean_s = float(df["Sales"].mean())
        std_s = float(df["Sales"].std()) or 1.0
        df["z_score"] = ((df["Sales"] - mean_s) / std_s).round(2)
        anoms = df[df["z_score"].abs() >= z_threshold].sort_values("z_score", ascending=False)
        records = []
        for _, r in anoms.iterrows():
            z = float(r["z_score"])
            records.append({
                "period": str(r[date_col]),
                "sales": round(float(r["Sales"]), 2),
                "profit": round(float(r["Profit"]), 2),
                "orders": int(r["Orders"]),
                "z_score": z,
                "type": "Spike" if z > 0 else "Dip",
                "severity": "Critical" if abs(z) >= 3.0 else "Notable",
            })
        return records

    daily_anoms = _flag(daily, "Date")
    monthly_anoms = _flag(monthly, "Month")

    return {
        "z_threshold": z_threshold,
        "monthly_stats": {
            "mean_sales": round(float(monthly["Sales"].mean()), 2),
            "std_sales": round(float(monthly["Sales"].std()), 2),
            "anomaly_count": len(monthly_anoms),
        },
        "daily_stats": {
            "mean_sales": round(float(daily["Sales"].mean()), 2),
            "std_sales": round(float(daily["Sales"].std()), 2),
            "anomaly_count": len(daily_anoms),
        },
        "monthly_anomalies": monthly_anoms[:20],
        "daily_anomalies": daily_anoms[:30],
    }


def generate_auto_insights(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Generate concise, actionable executive insights directly from the data."""
    if df.empty:
        return []

    insights: List[Dict[str, Any]] = []

    # 1. YoY Growth
    yearly = df.groupby("Year")["Sales"].sum().sort_index()
    if len(yearly) >= 2:
        prev_yr, last_yr = int(yearly.index[-2]), int(yearly.index[-1])
        yoy = ((yearly.iloc[-1] - yearly.iloc[-2]) / yearly.iloc[-2]) * 100
        insights.append({
            "category": "Growth",
            "tone": "positive" if yoy >= 0 else "warning",
            "title": f"{last_yr} Revenue {'Up' if yoy >= 0 else 'Down'} {abs(yoy):.1f}% YoY",
            "detail": f"Annual revenue moved from ${yearly.iloc[-2]:,.2f} in {prev_yr} to ${yearly.iloc[-1]:,.2f} in {last_yr}.",
        })

    # 2. Best Category by Margin & Revenue
    cat = df.groupby("Category").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
    cat["Margin"] = cat["Profit"] / cat["Sales"] * 100
    top_cat = cat["Sales"].idxmax()
    best_margin_cat = cat["Margin"].idxmax()
    insights.append({
        "category": "Category",
        "tone": "positive",
        "title": f"{top_cat} Leads Revenue & {best_margin_cat} Leads Margin",
        "detail": f"{top_cat} generated ${cat.loc[top_cat, 'Sales']:,.2f}. {best_margin_cat} delivers the strongest margin at {cat.loc[best_margin_cat, 'Margin']:.1f}%.",
    })

    # 3. Biggest Margin Leak (Sub-Category)
    sub = df.groupby("Sub-Category").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"), Discount=("Discount", "mean"))
    worst_sub = sub["Profit"].idxmin()
    worst_profit = float(sub.loc[worst_sub, "Profit"])
    if worst_profit < 0:
        insights.append({
            "category": "Profit Risk",
            "tone": "danger",
            "title": f"{worst_sub} Is Losing ${abs(worst_profit):,.2f}",
            "detail": f"Average discount on {worst_sub} is {sub.loc[worst_sub, 'Discount'] * 100:.1f}%. Capping steep discounts can recover substantial margin.",
        })

    # 4. Discount Cliff
    no_disc_margin = float(df.loc[df["Discount"] == 0, "Profit"].sum() / (df.loc[df["Discount"] == 0, "Sales"].sum() or 1) * 100)
    heavy_disc = df[df["Discount"] > 0.20]
    if not heavy_disc.empty:
        heavy_profit = float(heavy_disc["Profit"].sum())
        insights.append({
            "category": "Pricing",
            "tone": "danger" if heavy_profit < 0 else "warning",
            "title": f"Discounts Above 20% Total ${heavy_profit:,.2f} Profit",
            "detail": f"Orders with 0% discount earn {no_disc_margin:.1f}% margin, whereas >20% discounted orders represent {len(heavy_disc)} line items.",
        })

    # 5. Regional Performance
    reg = df.groupby("Region").agg(Sales=("Sales", "sum"), Profit=("Profit", "sum"))
    reg["Margin"] = reg["Profit"] / reg["Sales"] * 100
    top_reg = reg["Sales"].idxmax()
    weak_reg = reg["Profit"].idxmin()
    insights.append({
        "category": "Geography",
        "tone": "info",
        "title": f"{top_reg} Region Drives Highest Sales",
        "detail": f"{top_reg}: ${reg.loc[top_reg, 'Sales']:,.2f} ({reg.loc[top_reg, 'Margin']:.1f}% margin). {weak_reg} trails in profit (${reg.loc[weak_reg, 'Profit']:,.2f}).",
    })

    # 6. Shipping Speed
    ship = df.groupby("Ship Mode")["Ship_Days"].mean()
    fastest = ship.idxmin()
    insights.append({
        "category": "Operations",
        "tone": "info",
        "title": f"Fastest Fulfillment: {fastest} ({ship.loc[fastest]:.1f} days)",
        "detail": f"Overall average shipping lead time is {df['Ship_Days'].mean():.2f} days across {df['Order ID'].nunique():,} orders.",
    })

    return insights


def simulate_scenario(
    target_year: int = 2019,
    growth_rate_pct: float = 12.0,
    discount_delta_pct: float = 0.0,
    q4_boost_pct: float = 0.0,
    margin_shift_pct: float = 0.0,
) -> Dict[str, Any]:
    """
    What-If Scenario Simulator comparing the baseline forecast for target_year
    against adjusted commercial levers (growth, discount elasticity, Q4 surge, margin).
    """
    df_f = data_store.get_future_forecast()
    base_df = df_f[df_f["Year"] == target_year].copy()
    if base_df.empty:
        # Fallback to 2019 if year out of range
        base_df = df_f[df_f["Year"] == 2019].copy()
        target_year = 2019

    # Historical elasticity heuristic:
    # Lowering average discount slightly reduces top-line volume but improves margin strongly.
    # Raising discount boosts volume modestly but compresses margin sharply.
    volume_multiplier = max(0.75, 1.0 + (discount_delta_pct * 0.012))
    discount_margin_impact = -(discount_delta_pct * 0.55)

    years_ahead = max(1, target_year - 2017)
    base_cagr = 0.1483
    growth_ratio = ((1.0 + growth_rate_pct / 100.0) / (1.0 + base_cagr)) ** min(years_ahead, 3)

    months_out = []
    base_total_sales = 0.0
    base_total_profit = 0.0
    sim_total_sales = 0.0
    sim_total_profit = 0.0

    for _, r in base_df.iterrows():
        m_num = int(str(r["Month"]).split("-")[1])
        q4_factor = (1.0 + q4_boost_pct / 100.0) if m_num >= 10 else 1.0

        b_sales = float(r["Sales"])
        b_profit = float(r["Profit"])
        b_margin = float(r["Margin_Pct"])

        s_sales = round(b_sales * growth_ratio * volume_multiplier * q4_factor, 2)
        s_margin = max(-10.0, min(45.0, b_margin + margin_shift_pct + discount_margin_impact))
        s_profit = round(s_sales * (s_margin / 100.0), 2)

        base_total_sales += b_sales
        base_total_profit += b_profit
        sim_total_sales += s_sales
        sim_total_profit += s_profit

        months_out.append({
            "month": str(r["Month_Name"])[:3],
            "month_full": str(r["Month_Name"]),
            "baseline_sales": round(b_sales, 2),
            "scenario_sales": s_sales,
            "baseline_profit": round(b_profit, 2),
            "scenario_profit": s_profit,
            "scenario_margin_pct": round(s_margin, 2),
        })

    sales_delta = round(sim_total_sales - base_total_sales, 2)
    profit_delta = round(sim_total_profit - base_total_profit, 2)
    sales_delta_pct = round((sales_delta / base_total_sales) * 100, 2) if base_total_sales else 0.0
    profit_delta_pct = round((profit_delta / base_total_profit) * 100, 2) if base_total_profit else 0.0

    return {
        "target_year": target_year,
        "parameters": {
            "growth_rate_pct": growth_rate_pct,
            "discount_delta_pct": discount_delta_pct,
            "q4_boost_pct": q4_boost_pct,
            "margin_shift_pct": margin_shift_pct,
        },
        "summary": {
            "baseline_sales": round(base_total_sales, 2),
            "scenario_sales": round(sim_total_sales, 2),
            "sales_delta": sales_delta,
            "sales_delta_pct": sales_delta_pct,
            "baseline_profit": round(base_total_profit, 2),
            "scenario_profit": round(sim_total_profit, 2),
            "profit_delta": profit_delta,
            "profit_delta_pct": profit_delta_pct,
            "scenario_margin_pct": round((sim_total_profit / sim_total_sales) * 100, 2) if sim_total_sales else 0.0,
        },
        "monthly": months_out,
    }


def export_rfm_report() -> str:
    """Persist the RFM customer segmentation report to reports/customer_rfm.csv and return path."""
    df = data_store.get_cleaned_sales()
    rfm = compute_rfm_dataframe(df)
    rfm.to_csv(config.CUSTOMER_RFM_REPORT_PATH, index=False)
    return config.CUSTOMER_RFM_REPORT_PATH
