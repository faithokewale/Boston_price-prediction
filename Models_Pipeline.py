"""
All ML pipelines built on the Boston Housing dataset:
1. KNN Regression      -> predicts medv (continuous price)
2. Linear Regression   -> predicts medv (continuous price)
3. KNN Classifier      -> predicts high/low value (medv above/below median)
4. Logistic Regression -> predicts high/low value (medv above/below median)

Each model is a full sklearn Pipeline (imputer -> scaler -> model),
tuned with GridSearchCV where relevant, so it's a single object you
can save with joblib and reuse for prediction.
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# ----------------------------------------------------------------------
# 1. Load & prepare data
# ----------------------------------------------------------------------
df = pd.read_csv('BostonHousing.csv')
df = df.dropna(subset=['medv'])  # can't use rows with no target

# Regression target: medv itself
X = df.drop(columns=['medv'])
y_reg = df['medv']

# Classification target: is this house above the median price?
# (standard way to turn this dataset into a classification problem)
median_price = y_reg.median()
y_clf = (y_reg > median_price).astype(int)
print(f"Classification threshold (median medv): {median_price}")
print(f"Class balance: {y_clf.value_counts().to_dict()}\n")

# Shared split (same random_state so all 4 models are compared fairly)
X_train, X_test, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)
_, _, y_clf_train, y_clf_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

results = {}

# ----------------------------------------------------------------------
# 2. KNN Regression
# ----------------------------------------------------------------------
knn_reg_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', KNeighborsRegressor())
])
knn_reg_grid = {
    'model__n_neighbors': list(range(1, 31)),
    'model__weights': ['uniform', 'distance'],
    'model__p': [1, 2]
}
knn_reg_search = GridSearchCV(knn_reg_pipe, knn_reg_grid, cv=5,
                               scoring='neg_mean_squared_error', n_jobs=-1)
knn_reg_search.fit(X_train, y_reg_train)
knn_reg_best = knn_reg_search.best_estimator_
pred = knn_reg_best.predict(X_test)
results['KNN Regression'] = {
    'rmse': np.sqrt(mean_squared_error(y_reg_test, pred)),
    'mae': mean_absolute_error(y_reg_test, pred),
    'r2': r2_score(y_reg_test, pred),
    'best_params': knn_reg_search.best_params_
}
joblib.dump(knn_reg_best, 'knn_regression_model.pkl')

# ----------------------------------------------------------------------
# 3. Linear Regression
# ----------------------------------------------------------------------
lin_reg_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])
lin_reg_pipe.fit(X_train, y_reg_train)
pred = lin_reg_pipe.predict(X_test)
results['Linear Regression'] = {
    'rmse': np.sqrt(mean_squared_error(y_reg_test, pred)),
    'mae': mean_absolute_error(y_reg_test, pred),
    'r2': r2_score(y_reg_test, pred),
    'best_params': 'n/a (no hyperparameters tuned)'
}
joblib.dump(lin_reg_pipe, 'linear_regression_model.pkl')

# ----------------------------------------------------------------------
# 4. KNN Classifier
# ----------------------------------------------------------------------
knn_clf_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', KNeighborsClassifier())
])
knn_clf_grid = {
    'model__n_neighbors': list(range(1, 31)),
    'model__weights': ['uniform', 'distance'],
    'model__p': [1, 2]
}
knn_clf_search = GridSearchCV(knn_clf_pipe, knn_clf_grid, cv=5,
                               scoring='accuracy', n_jobs=-1)
knn_clf_search.fit(X_train, y_clf_train)
knn_clf_best = knn_clf_search.best_estimator_
pred = knn_clf_best.predict(X_test)
results['KNN Classifier'] = {
    'accuracy': accuracy_score(y_clf_test, pred),
    'precision': precision_score(y_clf_test, pred),
    'recall': recall_score(y_clf_test, pred),
    'f1': f1_score(y_clf_test, pred),
    'confusion_matrix': confusion_matrix(y_clf_test, pred).tolist(),
    'best_params': knn_clf_search.best_params_
}
joblib.dump(knn_clf_best, 'knn_classifier_model.pkl')

# ----------------------------------------------------------------------
# 5. Logistic Regression (linear classifier)
# ----------------------------------------------------------------------
log_reg_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=1000))
])
log_reg_pipe.fit(X_train, y_clf_train)
pred = log_reg_pipe.predict(X_test)
results['Logistic Regression'] = {
    'accuracy': accuracy_score(y_clf_test, pred),
    'precision': precision_score(y_clf_test, pred),
    'recall': recall_score(y_clf_test, pred),
    'f1': f1_score(y_clf_test, pred),
    'confusion_matrix': confusion_matrix(y_clf_test, pred).tolist(),
    'best_params': 'n/a (no hyperparameters tuned)'
}
joblib.dump(log_reg_pipe, 'logistic_regression_model.pkl')

# ----------------------------------------------------------------------
# 6. Print summary
# ----------------------------------------------------------------------
print("=" * 60)
print("REGRESSION MODELS (predicting medv)")
print("=" * 60)
for name in ['KNN Regression', 'Linear Regression']:
    r = results[name]
    print(f"\n{name}")
    print(f"  Best params: {r['best_params']}")
    print(f"  RMSE: {r['rmse']:.3f} | MAE: {r['mae']:.3f} | R2: {r['r2']:.3f}")

print("\n" + "=" * 60)
print(f"CLASSIFICATION MODELS (predicting above/below median price of {median_price})")
print("=" * 60)
for name in ['KNN Classifier', 'Logistic Regression']:
    r = results[name]
    print(f"\n{name}")
    print(f"  Best params: {r['best_params']}")
    print(f"  Accuracy: {r['accuracy']:.3f} | Precision: {r['precision']:.3f} | "
          f"Recall: {r['recall']:.3f} | F1: {r['f1']:.3f}")
    print(f"  Confusion matrix: {r['confusion_matrix']}")

import pickle
with open('all_results.pkl', 'wb') as f:
    pickle.dump(results, f)

print("\nAll 4 pipelines trained and saved as .pkl files.")