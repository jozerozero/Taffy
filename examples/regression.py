"""Regression with TaffyRegressor: point predictions and prediction intervals from the predicted quantiles."""
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from taffy import TaffyRegressor

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

reg = TaffyRegressor()  # paper protocol; downloads the weights on first use
reg.fit(X_train, y_train)

y_pred = reg.predict(X_test)  # mean of the predicted distribution
print(f"R2 {r2_score(y_test, y_pred):.4f}")

# Several outputs from one forward pass: the mean and a central 90 % interval.
out = reg.predict(X_test, output_type=["mean", "quantiles"], alphas=[0.05, 0.95])
low, high = out["quantiles"][:, 0], out["quantiles"][:, 1]
coverage = np.mean((y_test.to_numpy() >= low) & (y_test.to_numpy() <= high))
print(f"90 % interval: empirical coverage {coverage:.3f}, mean width {np.mean(high - low):.1f}")
