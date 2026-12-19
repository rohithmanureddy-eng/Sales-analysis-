import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
charts_dir = os.path.join(BASE_DIR, "charts")
os.makedirs(charts_dir, exist_ok=True)

show_plots = "--show" in sys.argv or os.environ.get("SHOW_PLOTS", "0") == "1"

def finish_plot():
    if show_plots:
        plt.show()
    plt.close()

df = pd.read_csv(os.path.join(BASE_DIR, "dataset", "cleaned_sales.csv"))

region_sales = df.groupby("Region")["Sales"].sum()

plt.figure(figsize=(8, 5))

region_sales.plot(kind="bar")

plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Total Sales")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "sales_by_region.png"))

finish_plot()


region_profit = df.groupby("Region")["Profit"].sum()

plt.figure(figsize=(8, 5))

region_profit.plot(kind="bar")

plt.title("Profit by Region")
plt.xlabel("Region")
plt.ylabel("Total Profit")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "profit_by_region.png"))

finish_plot()


category_sales = df.groupby("Category")["Sales"].sum()

plt.figure(figsize=(8, 5))

category_sales.plot(kind="bar")

plt.title("Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "sales_by_category.png"))

finish_plot()


category_profit = df.groupby("Category")["Profit"].sum()

plt.figure(figsize=(8, 5))

category_profit.plot(kind="bar")

plt.title("Profit by Category")
plt.xlabel("Category")
plt.ylabel("Total Profit")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "profit_by_category.png"))

finish_plot()

df["Order Date"] = pd.to_datetime(df["Order Date"])

df["Month"] = df["Order Date"].dt.to_period("M")

monthly_sales = df.groupby("Month")["Sales"].sum()

plt.figure(figsize=(12, 5))

monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "monthly_sales_trend.png"))

finish_plot()


monthly_profit = df.groupby("Month")["Profit"].sum()

plt.figure(figsize=(12, 5))

monthly_profit.plot(kind="line", marker="o")

plt.title("Monthly Profit Trend")
plt.xlabel("Month")
plt.ylabel("Total Profit")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "monthly_profit_trend.png"))

finish_plot()

segment_sales = df.groupby("Segment")["Sales"].sum()

plt.figure(figsize=(8, 5))

segment_sales.plot(kind="bar")

plt.title("Sales by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Total Sales")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "sales_by_segment.png"))

finish_plot()


top_products = df.groupby("Product Name")["Sales"].sum()

top_10_products = top_products.sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))

top_10_products.plot(kind="bar")

plt.title("Top 10 Products by Sales")
plt.xlabel("Product Name")
plt.ylabel("Total Sales")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "top_10_products.png"))

finish_plot()

ship_mode_sales = df.groupby("Ship Mode")["Sales"].sum()

plt.figure(figsize=(8, 5))

ship_mode_sales.plot(kind="bar")

plt.title("Sales by Ship Mode")
plt.xlabel("Shipping Method")
plt.ylabel("Total Sales")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "sales_by_ship_mode.png"))

finish_plot()


segment_profit = df.groupby("Segment")["Profit"].sum()

plt.figure(figsize=(8, 5))

segment_profit.plot(kind="bar")

plt.title("Profit by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Total Profit")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "profit_by_segment.png"))

finish_plot()

subcategory_sales = df.groupby("Sub-Category")["Sales"].sum()

subcategory_sales = subcategory_sales.sort_values(ascending=False)

plt.figure(figsize=(12, 6))

subcategory_sales.plot(kind="bar")

plt.title("Sales by Sub-Category")
plt.xlabel("Sub-Category")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "sales_by_subcategory.png"))

finish_plot()

subcategory_profit = df.groupby("Sub-Category")["Profit"].sum()

subcategory_profit = subcategory_profit.sort_values(ascending=False)

plt.figure(figsize=(12, 6))

subcategory_profit.plot(kind="bar")

plt.title("Profit by Sub-Category")
plt.xlabel("Sub-Category")
plt.ylabel("Total Profit")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "profit_by_subcategory.png"))

finish_plot()

state_sales = df.groupby("State")["Sales"].sum()

top_10_states = state_sales.sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))

top_10_states.plot(kind="bar")

plt.title("Top 10 States by Sales")
plt.xlabel("State")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "top_10_states.png"))

finish_plot()

plt.figure(figsize=(10, 6))

plt.scatter(df["Discount"], df["Profit"])

plt.title("Discount vs Profit")
plt.xlabel("Discount")
plt.ylabel("Profit")

plt.axhline(y=0, linestyle="--")

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "discount_vs_profit.png"))

finish_plot()

category_comparison = df.groupby("Category")[["Sales", "Profit"]].sum()

category_comparison.plot(kind="bar", figsize=(10, 6))

plt.title("Sales vs Profit by Category")
plt.xlabel("Category")
plt.ylabel("Amount")

plt.xticks(rotation=0)

plt.legend(["Sales", "Profit"])

plt.tight_layout()

plt.savefig(os.path.join(charts_dir, "sales_vs_profit.png"))

finish_plot()

print("ALL 15 CHARTS SAVED SUCCESSFULLY IN 'charts/' FOLDER")