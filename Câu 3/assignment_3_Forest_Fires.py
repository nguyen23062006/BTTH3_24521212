from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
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
    X = data.iloc[:, :-1]
    y = data.iloc[:, -1].to_numpy()
    return X, y

def standardize_data(X_train, X_test):
    columns = ["FFMC", "DMC", "DC", "ISI", "temp", "wind", "RH", "rain"]
    scaler = StandardScaler()
    X_train_std = X_train.copy()
    X_test_std = X_test.copy()
    X_train_std[columns] = scaler.fit_transform(X_train[columns])
    X_test_std[columns] = scaler.transform(X_test[columns])
    return X_train_std, X_test_std

data_path = Path(__file__).parent / "data" / "forestfires.csv"
data = pd.read_csv(data_path)
data = preprocess_data(data)
data = data.sample(frac=1, random_state=42, ignore_index=True)

train_data = data.iloc[:414]
test_data = data.iloc[414:]
X_train, y_train = organize_data(train_data)
X_test, y_test = organize_data(test_data)
X_train_std, X_test_std = standardize_data(X_train, X_test)

heatmap_data = X_train_std.drop(columns=["month", "day"])
heatmap_data["area"] = np.expm1(y_train)
sns.heatmap(heatmap_data.corr())
plt.savefig("heatmap_forest_fires.png", dpi=300, bbox_inches="tight")
plt.close()

removed = ["DMC"]
X_train_new = X_train_std.drop(columns=removed)
X_test_new = X_test_std.drop(columns=removed)
print("Removed columns:", ", ".join(removed))

for name, train, test in [("Original data", X_train, X_test),("Preprocessed data", X_train_new, X_test_new)]:
    lr_model = LinearRegression()
    lr_model.fit(train.to_numpy(), y_train)
    y_hat = lr_model.predict(test.to_numpy())
    rmse = lr_model.evaluate(y_test, y_hat)
    print(f"RMSE({name}):", rmse)
