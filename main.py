# main.py
import pandas as pd

try:
    df1 = pd.read_csv("outputs/results/module1_metrics.csv")
    print("📊 Module 1 Metrics:")
    print(df1)
except FileNotFoundError:
    print("⚠️ Module 1 results not found. Run module1_car_purchase.py first.")

# Add module2 and module3 later here.
