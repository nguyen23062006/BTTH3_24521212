from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from linear_regression import LinearRegression

def convert_month2int(month: str) -> int:
    month_dict = { "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
    return month_dict[month]

def convert_date2int(date: str) -> int:
    date_dict = { "sun": 1, "mon": 2, "tue": 3, "wed": 4, "thu": 5, "fri": 6, "sat": 7}
    return date_dict[date]

def preprocess_data(data: pd.DataFrame):
    data["month"] = data["month"].map(convert_month2int)
    data["day"] = data["day"].map(convert_date2int)
    data["area"] = np.log1p(data["area"])
    return data

def organize_data(data: pd.DataFrame):
    X = data.iloc[:, :-1].to_numpy()
    y = data.iloc[:, -1].to_numpy()
    return X, y

data_path = Path(__file__).parent / "data" / "forestfires.csv"
data = pd.read_csv(data_path)
data = preprocess_data(data)
data = data.sample(frac=1, random_state=42, ignore_index=True)

train_data = data.iloc[:414]
test_data = data.iloc[414:]
X_train, y_train = organize_data(train_data)
X_test, y_test = organize_data(test_data)

manual_model = LinearRegression()

for name, model in [("NumPy", manual_model), ("Scikit-learn", SklearnLinearRegression())]:
    model.fit(X_train, y_train)
    y_hat = model.predict(X_test)
    rmse = manual_model.evaluate(y_test, y_hat)
    print(f"RMSE({name}):", rmse)
