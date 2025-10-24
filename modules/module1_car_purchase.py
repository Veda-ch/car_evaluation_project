# modules/module1_car_purchase.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from catboost import CatBoostRegressor
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings("ignore")

# ==========================================================
# SETUP
# ==========================================================
os.makedirs("outputs/results", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/logs", exist_ok=True)

print("\n🚀 Starting Module 1: Car Purchase Dataset")
print("---------------------------------------------------")

# ==========================================================
# LOAD DATA
# ==========================================================
try:
    df = pd.read_csv("data/car_purchasing.csv", encoding='utf-8')
except UnicodeDecodeError:
    df = pd.read_csv("data/car_purchasing.csv", encoding='latin1')

print(f"✅ Dataset loaded successfully! Shape: {df.shape}")

# ==========================================================
# BASIC PREPROCESSING
# ==========================================================
print("🧹 Preprocessing data...")

# Drop missing values
df.dropna(inplace=True)

# Encode categorical features
label_enc = LabelEncoder()
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = label_enc.fit_transform(df[col])

# Define features and target
X = df.drop(columns=["car purchase amount"])
y = df["car purchase amount"]

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================================
# BALANCE DATA (SMOTE)
# ==========================================================
print("⚖️ Applying SMOTE (if applicable)...")
try:
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_scaled, y)
    print(f"✅ After SMOTE: {X_res.shape}")
except:
    print("⚠️ SMOTE skipped (target is continuous). Proceeding without resampling.")
    X_res, y_res = X_scaled, y

# ==========================================================
# TRAIN/TEST SPLIT
# ==========================================================
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
print("✂️ Data split into train and test sets.")

# ==========================================================
# MODEL 1: RANDOM FOREST
# ==========================================================
print("\n🌲 Training Random Forest Regressor...")
rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
print(f"✅ Random Forest → R²: {rf_r2:.4f}")

joblib.dump(rf, "outputs/models/rf_model.pkl")

# ==========================================================
# MODEL 2: CATBOOST
# ==========================================================
print("\n🐈 Training CatBoost Regressor...")

# Auto GPU detection
try:
    from catboost.utils import get_gpu_device_count
    if get_gpu_device_count() > 0:
        task_type = "GPU"
        print("⚡ GPU detected — using GPU acceleration for CatBoost.")
    else:
        task_type = "CPU"
        print("💻 No GPU found — training on CPU.")
except Exception:
    task_type = "CPU"
    print("💻 Defaulting to CPU for CatBoost.")

cat = CatBoostRegressor(
    iterations=500,
    learning_rate=0.1,
    depth=6,
    task_type=task_type,
    verbose=0
)
cat.fit(X_train, y_train)
cat_pred = cat.predict(X_test)
cat_r2 = r2_score(y_test, cat_pred)
cat_mae = mean_absolute_error(y_test, cat_pred)
cat_mse = mean_squared_error(y_test, cat_pred)
print(f"✅ CatBoost → R²: {cat_r2:.4f}")

joblib.dump(cat, "outputs/models/catboost_model.pkl")

# ==========================================================
# MODEL 3: LINEAR REGRESSION
# ==========================================================
print("\n📈 Training Linear Regression...")
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_r2 = r2_score(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_mse = mean_squared_error(y_test, lr_pred)
print(f"✅ Linear Regression → R²: {lr_r2:.4f}")

# ==========================================================
# MODEL 4: POLYNOMIAL REGRESSION
# ==========================================================
print("\n🔢 Training Polynomial Regression (degree=2)...")
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_train)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y_train)
poly_pred = poly_reg.predict(poly.transform(X_test))
poly_r2 = r2_score(y_test, poly_pred)
poly_mae = mean_absolute_error(y_test, poly_pred)
poly_mse = mean_squared_error(y_test, poly_pred)
print(f"✅ Polynomial Regression → R²: {poly_r2:.4f}")

# ==========================================================
# CORRELATION HEATMAP
# ==========================================================
print("\n📊 Generating correlation heatmap...")
corr = df.corr(numeric_only=True)
plt.figure(figsize=(10, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/plots/correlation_heatmap.png")
plt.close()
print("🖼️ Correlation heatmap saved to outputs/plots/")

# ==========================================================
# SAVE METRICS
# ==========================================================
metrics = pd.DataFrame({
    "Model": ["Random Forest", "CatBoost", "Linear Regression", "Polynomial Regression"],
    "R2 Score": [rf_r2, cat_r2, lr_r2, poly_r2],
    "MAE": [rf_mae, cat_mae, lr_mae, poly_mae],
    "MSE": [rf_mse, cat_mse, lr_mse, poly_mse]
})

metrics.to_csv("outputs/results/module1_metrics.csv", index=False)
print("📁 Metrics saved to outputs/results/module1_metrics.csv")

# ==========================================================
# DONE
# ==========================================================
print("\n🎉 Module 1 Completed Successfully!")
print("---------------------------------------------------")
