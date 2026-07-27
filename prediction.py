import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv('BostonHousing.csv')
print(df.shape)
print(df.isna().sum()[df.isna().sum() > 0])

df = df.dropna(subset=['medv'])  # can't use rows without a target

X = df.drop(columns=['medv'])
y = df['medv']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# KNN is distance-based -> scaling is essential; impute any remaining NaNs first
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('knn', KNeighborsRegressor())
])

param_grid = {
    'knn__n_neighbors': list(range(1, 31)),
    'knn__weights': ['uniform', 'distance'],
    'knn__p': [1, 2]  # 1=manhattan, 2=euclidean
}

grid = GridSearchCV(pipe, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Test RMSE: {rmse:.3f}")
print(f"Test MAE:  {mae:.3f}")
print(f"Test R2:   {r2:.3f}")

# Compare against a default (unscaled, k=5) KNN to show why scaling matters
naive = KNeighborsRegressor(n_neighbors=5)
naive.fit(X_train.fillna(X_train.median()), y_train)
y_pred_naive = naive.predict(X_test.fillna(X_train.median()))
print(f"\nUnscaled KNN (k=5) RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_naive)):.3f}, R2: {r2_score(y_test, y_pred_naive):.3f}")

import joblib
joblib.dump(best_model, 'knn_model.pkl')

results = {
    'y_test': y_test.values,
    'y_pred': y_pred,
    'best_params': grid.best_params_,
    'rmse': rmse, 'mae': mae, 'r2': r2,
    'cv_results': grid.cv_results_
}
import pickle
with open('results.pkl', 'wb') as f:
    pickle.dump(results, f)
print("\nDone.")