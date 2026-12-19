
import os
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_dir = os.path.join(BASE_DIR, "dataset")
reports_dir = os.path.join(BASE_DIR, "reports")
os.makedirs(reports_dir, exist_ok=True)

previous = pd.read_csv(os.path.join(dataset_dir, "previous_prediction_results.csv"))
seasonal = pd.read_csv(os.path.join(dataset_dir, "seasonal_prediction_results.csv"))

previous_mae = mean_absolute_error(
    previous["Actual Sales"],
    previous["Predicted Sales"]
)

previous_r2 = r2_score(
    previous["Actual Sales"],
    previous["Predicted Sales"]
)

seasonal_mae = mean_absolute_error(
    seasonal["Actual Sales"],
    seasonal["Predicted Sales"]
)

seasonal_r2 = r2_score(
    seasonal["Actual Sales"],
    seasonal["Predicted Sales"]
)

evaluation = pd.DataFrame({
    "Model": ["Previous Model", "Seasonal Model"],
    "MAE": [previous_mae, seasonal_mae],
    "R2 Score": [previous_r2, seasonal_r2]
})

evaluation.to_csv(os.path.join(reports_dir, "legacy_model_evaluation.csv"), index=False)

# Preserve advanced multi-model leaderboard if already present
eval_path = os.path.join(reports_dir, "model_evaluation.csv")
if not os.path.exists(eval_path):
    evaluation.to_csv(eval_path, index=False)

print(evaluation)
print("\nMODEL EVALUATION RESULTS SAVED SUCCESSFULLY")
