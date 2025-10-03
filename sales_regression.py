import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# === File Paths ===
train_path = os.path.join("data", "train.csv")
holidays_path = os.path.join("data", "holidays_events.csv")
plots_dir = "plots"
os.makedirs(plots_dir, exist_ok=True)

# === Load Data ===
train = pd.read_csv(train_path, parse_dates=["date"])
holidays = pd.read_csv(holidays_path, parse_dates=["date"])

# === Feature Engineering ===
# Aggregate daily sales
df = train.groupby("date")["sales"].sum().reset_index()

# Add day of week
df["day_of_week"] = df["date"].dt.dayofweek  # 0=Monday, 6=Sunday

# Add is_holiday flag
holidays["holiday_flag"] = 1
df = df.merge(holidays[["date", "holiday_flag"]], on="date", how="left")
df["holiday_flag"] = df["holiday_flag"].fillna(0)

# Add promotions feature (using transactions as proxy if available)
# For simplicity, we assume promotions are embedded in 'transactions.csv'
# Otherwise, skip or create dummy promotions
# Here, we just create a dummy random promotion feature for demonstration
import numpy as np
np.random.seed(42)
df["promotion_flag"] = np.random.randint(0, 2, size=len(df))

# === Select Features & Target ===
X = df[["day_of_week", "holiday_flag", "promotion_flag"]]
y = df["sales"]

# === Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# === Linear Regression Model ===
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# === Evaluation ===
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")
print(f"R^2 Score: {r2:.4f}")

# === Plot Predictions vs Actual ===
plt.figure(figsize=(14,6))
plt.plot(df["date"][-len(y_test):], y_test, label="Actual Sales", color="blue")
plt.plot(df["date"][-len(y_test):], y_pred, label="Predicted Sales", color="orange")
plt.title("Linear Regression Sales Prediction")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plot_path = os.path.join(plots_dir, "linear_regression_sales.png")
plt.savefig(plot_path, dpi=300)
plt.show()

print(f"✅ Plot saved to {plot_path}")
