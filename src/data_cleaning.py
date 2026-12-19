
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
file_path = os.path.join(BASE_DIR, "dataset", "commonsales22.csv")

if not os.path.isfile(file_path):
    print(f"Dataset not found at: {file_path}")
    raise SystemExit

df = pd.read_csv(file_path, encoding="latin1")

df.columns = df.columns.str.strip()

date_columns = ["Order Date", "Ship Date"]

for column in date_columns:
    df[column] = pd.to_datetime(
        df[column],
        format="mixed",
        errors="coerce"
    )

numeric_columns = [
    "Sales",
    "Quantity",
    "Discount",
    "Profit"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


df.drop_duplicates(inplace=True)


print("\nDATE CONVERSION CHECK")

for column in date_columns:
    print(column, df[column].isna().sum())

output_path = os.path.join(BASE_DIR, "dataset", "cleaned_sales.csv")
df.to_csv(output_path, index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY")


print("\nDATASET LOADED SUCCESSFULLY")

print("\nFIRST FIVE RECORDS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nDATASET INFORMATION")
df.info()
