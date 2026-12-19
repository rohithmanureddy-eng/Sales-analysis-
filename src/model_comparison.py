
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_dir = os.path.join(BASE_DIR, "dataset")
charts_dir = os.path.join(BASE_DIR, "charts")
os.makedirs(charts_dir, exist_ok=True)

show_plots = "--show" in sys.argv or os.environ.get("SHOW_PLOTS", "0") == "1"

previous = pd.read_csv(os.path.join(dataset_dir, "previous_prediction_results.csv"))
seasonal = pd.read_csv(os.path.join(dataset_dir, "seasonal_prediction_results.csv"))

months = range(1, len(previous) + 1)

plt.figure(figsize=(12, 6))

plt.plot(months, previous["Actual Sales"],
         marker="o", label="Actual Sales")

plt.plot(months, previous["Predicted Sales"],
         marker="s", label="Previous Model")

plt.plot(months, seasonal["Predicted Sales"],
         marker="^", label="Seasonal Model")

plt.title("Actual vs Predicted Monthly Sales")
plt.xlabel("Test Month")
plt.ylabel("Sales")
plt.xticks(months)
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(charts_dir, "model_comparison.png"))

if show_plots:
    plt.show()
plt.close()

print("MODEL COMPARISON GRAPH SAVED SUCCESSFULLY")
