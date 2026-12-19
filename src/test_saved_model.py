"""
Test Saved Champion Model - Inference Demonstration
"""
import os
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from advanced_model_training import forecast_future_month

if __name__ == "__main__":
    print("LOADING CHAMPION MODEL FOR INFERENCE...")
    # Test inference for Month 49 (January 2018)
    prediction = forecast_future_month(month_number=49, month_name=1)
    print("MODEL LOADED SUCCESSFULLY")
    if isinstance(prediction, dict):
        print(f"PREDICTED SALES (Month 49, Jan 2018): ${prediction['sales']:,.2f}")
        print(f"PREDICTED PROFIT: ${prediction['profit']:,.2f}")
        print(f"PREDICTED ORDERS: {prediction['orders']}")
        print(f"PREDICTED QUANTITY: {prediction['quantity']}")
        print(f"PREDICTED MARGIN: {prediction['margin_pct']}%")
        print(f"AVERAGE ORDER VALUE: ${prediction['avg_order_value']:,.2f}")
    else:
        print(f"PREDICTED SALES (Month 49, Jan 2018): ${float(prediction):,.2f}")
