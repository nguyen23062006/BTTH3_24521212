from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from linear_regression import LinearRegression

def organize_data(data: pd.DataFrame):
    features = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "sunshine_duration", "wind_speed_10m_max"]
    X = data[features]
    y = np.log1p(data["precipitation_sum"].to_numpy())
    return X, y

def standardize_data(X_train, X_test):
    scaler = StandardScaler().set_output(transform="pandas")
    return scaler.fit_transform(X_train), scaler.transform(X_test)

data_path = Path(__file__).parent / "data" / "weather_daily.csv"
data = pd.read_csv(data_path, parse_dates=["time"])
years = data["time"].dt.year

train_data = data[years.between(2021, 2024)]
test_data = data[years == 2025]
X_train, y_train = organize_data(train_data)
X_test, y_test = organize_data(test_data)
X_train_std, X_test_std = standardize_data(X_train, X_test)

heatmap_data = X_train_std.copy()
heatmap_data["precipitation_sum"] = train_data["precipitation_sum"]
sns.heatmap(heatmap_data.corr())
plt.savefig("heatmap_weather_daily.png", dpi=300, bbox_inches="tight")
plt.close()

removed = ["temperature_2m_min", "temperature_2m_mean"]
X_train_new = X_train_std.drop(columns=removed)
X_test_new = X_test_std.drop(columns=removed)
print("Removed columns:", ", ".join(removed))

for name, train, test in [("Original data", X_train, X_test),("Preprocessed data", X_train_new, X_test_new)]:
    lr_model = LinearRegression()
    lr_model.fit(train.to_numpy(), y_train)
    y_hat = lr_model.predict(test.to_numpy())
    rmse = lr_model.evaluate(y_test, y_hat)
    print(f"RMSE({name}):", rmse)
