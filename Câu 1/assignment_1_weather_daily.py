from pathlib import Path
import numpy as np
import pandas as pd
from linear_regression import LinearRegression

def organize_data(data: pd.DataFrame):
    features = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "sunshine_duration", "wind_speed_10m_max"]
    X = data[features].to_numpy()
    y = np.log1p(data["precipitation_sum"].to_numpy())
    return X, y

data_path = Path(__file__).parent / "data" / "weather_daily.csv"
data = pd.read_csv(data_path, parse_dates=["time"])
years = data["time"].dt.year

train_data = data[years.between(2021, 2024)]
test_data = data[years == 2025]
X_train, y_train = organize_data(train_data)
X_test, y_test = organize_data(test_data)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_hat = lr_model.predict(X_test)
rmse = lr_model.evaluate(y_test, y_hat)

print("The root mean squared error is:", rmse)
