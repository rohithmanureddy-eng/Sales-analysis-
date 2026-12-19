
import os
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_dir = os.path.join(BASE_DIR, "dataset")

previous = pd.read_csv(os.path.join(dataset_dir, "previous_prediction_results.csv"))
seasonal = pd.read_csv(os.path.join(dataset_dir, "seasonal_prediction_results.csv"))

# Previous Model Evaluation
previous_mae = mean_absolute_error(
    previous["Actual Sales"],
    previous["Predicted Sales"]
)

previous_r2 = r2_score(
    previous["Actual Sales"],
    previous["Predicted Sales"]
)

# Seasonal Model Evaluation
seasonal_mae = mean_absolute_error(
    seasonal["Actual Sales"],
    seasonal["Predicted Sales"]
)

seasonal_r2 = r2_score(
    seasonal["Actual Sales"],
    seasonal["Predicted Sales"]
)

print("PREVIOUS MODEL")
print("MAE:", round(previous_mae, 2))
print("R2 Score:", round(previous_r2, 4))

print("\nSEASONAL MODEL")
print("MAE:", round(seasonal_mae, 2))
print("R2 Score:", round(seasonal_r2, 4))

# Best Model
if previous_mae < seasonal_mae:
    print("\nBEST MODEL: PREVIOUS MODEL")
else:
    print("\nBEST MODEL: SEASONAL MODEL")
