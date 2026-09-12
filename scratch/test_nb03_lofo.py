import os
import sys

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

df_wide_03 = pd.read_csv("clean_tables/multi_era_trajectory_features_interpolated_wide.csv")

TRAJ_FEATURE_NAMES_03 = [
    c for c in df_wide_03.columns 
    if any(c.endswith(sfx) for sfx in ['_slope', '_delta'])
] + ['distance_from_border']

logo = LeaveOneGroupOut()
groups = df_wide_03['Field_ID'].values
X = df_wide_03[TRAJ_FEATURE_NAMES_03].values
y_4c = df_wide_03['Aleket_cnt'].values
y_3c = df_wide_03['Aleket_grouped'].values

oof_probs_4c = np.zeros((len(df_wide_03), 4))
oof_preds_4c = np.zeros(len(df_wide_03), dtype=int)

oof_probs_3c = np.zeros((len(df_wide_03), 3))
oof_preds_3c = np.zeros(len(df_wide_03), dtype=int)

feature_importances_4c = []
feature_importances_3c = []

lofo_train_losses = []
lofo_test_losses = []
lofo_train_accs = []
lofo_test_accs = []

print(f"Running 38-Fold LOFO across {len(np.unique(groups))} fields...")

for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y_4c, groups=groups), start=1):
    X_train, y_train_4c = X[train_idx], y_4c[train_idx]
    X_test, y_test_4c = X[test_idx], y_4c[test_idx]
    
    y_train_3c = y_3c[train_idx]
    y_test_3c = y_3c[test_idx]
    
    # 1. 4-Class Model
    clf_4c = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=4,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss',
        n_jobs=-1
    )
    clf_4c.fit(X_train, y_train_4c)
    
    probs_4c = clf_4c.predict_proba(X_test)
    oof_probs_4c[test_idx] = probs_4c
    oof_preds_4c[test_idx] = np.argmax(probs_4c, axis=1)
    feature_importances_4c.append(clf_4c.feature_importances_)
    
    # 2. 3-Class Grouped Model
    clf_3c = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric=['mlogloss', 'merror'],
        n_jobs=-1
    )
    clf_3c.fit(
        X_train, y_train_3c,
        eval_set=[(X_train, y_train_3c), (X_test, y_test_3c)],
        verbose=False
    )
    
    probs_3c = clf_3c.predict_proba(X_test)
    oof_probs_3c[test_idx] = probs_3c
    oof_preds_3c[test_idx] = np.argmax(probs_3c, axis=1)
    feature_importances_3c.append(clf_3c.feature_importances_)
    
    evals = clf_3c.evals_result()
    lofo_train_losses.append(evals['validation_0']['mlogloss'])
    lofo_test_losses.append(evals['validation_1']['mlogloss'])
    lofo_train_accs.append([1.0 - err for err in evals['validation_0']['merror']])
    lofo_test_accs.append([1.0 - err for err in evals['validation_1']['merror']])

print("LOFO complete. Computing mean curves...")
mean_train_loss = np.mean(lofo_train_losses, axis=0)
mean_test_loss = np.mean(lofo_test_losses, axis=0)
mean_train_acc = np.mean(lofo_train_accs, axis=0) * 100
mean_test_acc = np.mean(lofo_test_accs, axis=0) * 100

print(f"Min OOF Loss: {min(mean_test_loss):.4f} at round {list(mean_test_loss).index(min(mean_test_loss)) + 1}")
print(f"Peak OOF Acc: {max(mean_test_acc):.2f}% at round {list(mean_test_acc).index(max(mean_test_acc)) + 1}")
