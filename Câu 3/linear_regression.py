import numpy as np

class LinearRegression:
    def __init__(self):
        self._W = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.column_stack((np.ones(len(X)), X))
        cov = X.T @ X
        inv_cov = np.linalg.inv(cov)
        self._W = inv_cov @ X.T @ y

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.column_stack((np.ones(len(X)), X))
        return X @ self._W

    def log_invert_transform(self, y: np.ndarray) -> np.ndarray:
        return np.expm1(y)

    def evaluate(self, y: np.ndarray, y_hat: np.ndarray) -> float:
        y = self.log_invert_transform(y)
        y_hat = self.log_invert_transform(y_hat)
        mse = np.mean((y - y_hat) ** 2)
        return np.sqrt(mse)
