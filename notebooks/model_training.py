import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Paths
data_path = "../data/processed/channel_months_cleaned.csv"
model_dir = "../results/models"
plots_path = "../results/plots"

os.makedirs(model_dir, exist_ok=True)
os.makedirs(plots_path, exist_ok=True)

# Load cleaned data
df = pd.read_csv(data_path)
print("✅ Data Loaded — Shape:", df.shape)
df.head()

# Ensure numeric types and create derived features used by the model
numeric_cols = [
    "avg_views_per_video", "avg_likes_per_video", "avg_comments_per_video",
    "total_views_now", "subscribers_now"
]
for c in numeric_cols:
    df[c] = pd.to_numeric(df.get(c, 0), errors="coerce").fillna(0)

if "engagement_rate" not in df.columns:
    # engagement_rate = (likes + comments) / avg_views_per_video (guard divide-by-zero)
    df["engagement_rate"] = (df["avg_likes_per_video"] + df["avg_comments_per_video"]) / df["avg_views_per_video"].replace({0: np.nan})
    df["engagement_rate"] = df["engagement_rate"].fillna(0)

if "views_per_subscriber" not in df.columns:
    # views per subscriber = avg views per video / subscribers_now (guard divide-by-zero)
    df["views_per_subscriber"] = df["avg_views_per_video"] / df["subscribers_now"].replace({0: np.nan})
    df["views_per_subscriber"] = df["views_per_subscriber"].fillna(0)

# If no subs_next column, simulate it for now (add small random change)
if "subs_next" not in df.columns:
    df["subs_next"] = df["subscribers_now"] * (1 + np.random.uniform(0.01, 0.15, len(df)))

# Define features and target
features = [
    "avg_views_per_video",
    "avg_likes_per_video",
    "avg_comments_per_video",
    "engagement_rate",
    "views_per_subscriber"
]

target = "subs_next"

X = df[features]
y = df[target]

print("✅ Features Selected:")
print(X.head())
# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"🔹 Train size: {X_train.shape}, Test size: {X_test.shape}")
# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Features Scaled.")

# Train model base
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

y_pred_lr = lr_model.predict(X_test_scaled)

mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)

print(f"📈 Linear Regression Results:")
print(f"MAE: {mae_lr:.2f}, RMSE: {rmse_lr:.2f}, R²: {r2_lr:.2f}")
# Train model advanced
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print(f"\n🌲 Random Forest Results:")
print(f"MAE: {mae_rf:.2f}, RMSE: {rmse_rf:.2f}, R²: {r2_rf:.2f}")
# compare predictions
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [mae_lr, mae_rf],
    "RMSE": [rmse_lr, rmse_rf],
    "R²": [r2_lr, r2_rf]
})
print(results)
# plot actual vs predicted
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred_rf, color="blue", alpha=0.6)
plt.xlabel("Actual Subscribers (Next Month)")
plt.ylabel("Predicted Subscribers")
plt.title("Actual vs Predicted Subscribers — Random Forest")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{plots_path}/actual_vs_predicted.png")
plt.show()
# Save the best model
joblib.dump(rf_model, f"{model_dir}/random_forest_model.pkl")
joblib.dump(scaler, f"{model_dir}/scaler.pkl")

print("💾 Model and Scaler Saved Successfully!")
