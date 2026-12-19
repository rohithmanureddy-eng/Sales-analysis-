
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_path = os.path.join(BASE_DIR, "dataset", "cleaned_sales.csv")

df = pd.read_csv(input_path)

df["Order Date"] = pd.to_datetime(df["Order Date"])

df["Ship Date"] = pd.to_datetime(df["Ship Date"])

print("\n===== OVERALL SALES ANALYSIS =====")

total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
total_quantity = df["Quantity"].sum()
total_orders = df["Order ID"].nunique()
total_customers = df["Customer ID"].nunique()

print("Total Sales:", round(total_sales, 2))
print("Total Profit:", round(total_profit, 2))
print("Total Quantity:", total_quantity)
print("Total Orders:", total_orders)
print("Total Customers:", total_customers)

print("\n===== REGION ANALYSIS =====")

region_analysis = df.groupby("Region").agg({
    "Sales": "sum",
    "Profit": "sum"
}).round(2)

print(region_analysis)

print("\n===== CATEGORY ANALYSIS =====")

category_analysis = df.groupby("Category").agg({
    "Sales": "sum",
    "Profit": "sum",
    "Quantity": "sum"
}).round(2)

print(category_analysis)


best_region = region_analysis["Sales"].idxmax()

print("\nHighest Sales Region:", best_region)


best_category = category_analysis["Sales"].idxmax()

print("Highest Sales Category:", best_category)


reports_dir = os.path.join(BASE_DIR, "reports")
os.makedirs(reports_dir, exist_ok=True)

region_analysis.to_csv(os.path.join(reports_dir, "region_analysis.csv"))

category_analysis.to_csv(os.path.join(reports_dir, "category_analysis.csv"))

print("\nANALYSIS COMPLETED SUCCESSFULLY")
