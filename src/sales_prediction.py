import os
import pickle
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression 
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_dir = os.path.join(BASE_DIR, "dataset")
models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(dataset_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)

df = pd.read_csv(os.path.join(dataset_dir, "cleaned_sales.csv"))
df["Order Date"] = pd.to_datetime(df["Order Date"])

df["Month"] = df["Order Date"].dt.to_period("M")

monthly_sales = df.groupby("Month").agg({
    "Sales": "sum",
    "Profit": "sum",
    "Quantity": "sum",
    "Order ID": "nunique"
}).rename(columns={"Order ID": "Orders"}).reset_index()

monthly_sales["Sales"] = monthly_sales["Sales"].round(2)
monthly_sales["Profit"] = monthly_sales["Profit"].round(2)
monthly_sales["Margin_Pct"] = ((monthly_sales["Profit"] / monthly_sales["Sales"]) * 100).round(2)
monthly_sales["Avg_Order_Value"] = (monthly_sales["Sales"] / monthly_sales["Orders"]).round(2)

print("\nMONTHLY SALES DATA")
print(monthly_sales)

monthly_sales.to_csv(os.path.join(dataset_dir, "monthly_sales.csv"), index=False)
print("\nMONTHLY SALES DATA SAVED SUCCESSFULLY")


monthly_sales["Month_Number"] = range(1, len(monthly_sales) + 1)

monthly_sales["Month_Name"] = pd.to_datetime(
    monthly_sales["Month"].astype(str)
).dt.month
monthly_sales["Month_Sin"] = np.sin(
    2 * np.pi * monthly_sales["Month_Name"] / 12
)

monthly_sales["Month_Cos"] = np.cos(
    2 * np.pi * monthly_sales["Month_Name"] / 12
)
X = monthly_sales[["Month_Number", "Month_Name"]]
y = monthly_sales["Sales"]

print("\nINPUT DATA (X)")
print(X.head())

print("\nOUTPUT DATA (Y)")
print(y.head())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

print("\nTRAINING DATA")
print(X_train.shape)

print("\nTESTING DATA")
print(X_test.shape)

print("\nTRAINING OUTPUT")
print(y_train.shape)

print("\nTESTING OUTPUT")
print(y_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)

model_path = os.path.join(models_dir, "best_sales_model.pkl")
with open(model_path, "wb") as file:
    pickle.dump(model, file)

print("\nBEST MODEL SAVED SUCCESSFULLY")

y_pred = model.predict(X_test)

print("\nACTUAL SALES")
print(y_test.values)
print("\nPREDICTED SALES")
print(y_pred)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nMODEL ACCURACY")
print("MAE:", mae)
print("R2 Score:", r2)

results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

results_path = os.path.join(dataset_dir, "prediction_results.csv")
results.to_csv(results_path, index=False)

print("\nPREDICTION RESULTS SAVED SUCCESSFULLY")