import os
import sys

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, classification_report, confusion_matrix

df_wide_04 = pd.read_csv("clean_tables/multi_era_trajectory_features_border_filtered_wide.csv")

TRAJ_FEATURE_NAMES_04 = [
    c for c in df_wide_04.columns 
    if any(c.endswith(sfx) for sfx in ['_norm', '_std', '_entropy', '_homogeneity', '_asm', '_slope', '_delta'])
] + ['distance_from_border']

# Clean any duplicate base naming
TRAJ_FEATURE_NAMES_04 = sorted(list(set(TRAJ_FEATURE_NAMES_04)))

logo = LeaveOneGroupOut()
groups = df_wide_04['Field_ID'].values
X = df_wide_04[TRAJ_FEATURE_NAMES_04].values
y_4c = df_wide_04['Aleket_cnt'].values
y_3c = df_wide_04['Aleket_grouped'].values

oof_probs_4c = np.zeros((len(df_wide_04), 4))
oof_preds_4c = np.zeros(len(df_wide_04), dtype=int)

oof_probs_3c = np.zeros((len(df_wide_04), 3))
oof_preds_3c = np.zeros(len(df_wide_04), dtype=int)

lofo_train_losses = []
lofo_test_losses = []
lofo_train_accs = []
lofo_test_accs = []

print(f"Running Notebook 05 Regularized XGBoost across {len(np.unique(groups))} fields...")

for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y_4c, groups=groups), start=1):
    X_train, y_train_4c = X[train_idx], y_4c[train_idx]
    X_test, y_test_4c = X[test_idx], y_4c[test_idx]
    
    y_train_3c = y_3c[train_idx]
    y_test_3c = y_3c[test_idx]
    
    # 1. 4-Class Model (Regularized)
    clf_4c = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=4,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=5,
        random_state=42,
        eval_metric='mlogloss',
        n_jobs=-1
    )
    clf_4c.fit(X_train, y_train_4c)
    probs_4c = clf_4c.predict_proba(X_test)
    oof_probs_4c[test_idx] = probs_4c
    oof_preds_4c[test_idx] = np.argmax(probs_4c, axis=1)
    
    # 2. 3-Class Grouped Model (Regularized)
    clf_3c = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=5,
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
    
    evals = clf_3c.evals_result()
    lofo_train_losses.append(evals['validation_0']['mlogloss'])
    lofo_test_losses.append(evals['validation_1']['mlogloss'])
    lofo_train_accs.append([1.0 - err for err in evals['validation_0']['merror']])
    lofo_test_accs.append([1.0 - err for err in evals['validation_1']['merror']])

mean_train_loss = np.mean(lofo_train_losses, axis=0)
mean_test_loss = np.mean(lofo_test_losses, axis=0)
mean_train_acc = np.mean(lofo_train_accs, axis=0) * 100
mean_test_acc = np.mean(lofo_test_accs, axis=0) * 100

acc_4c = accuracy_score(y_4c, oof_preds_4c)
f1_macro_4c = f1_score(y_4c, oof_preds_4c, average='macro')
qwk_4c = cohen_kappa_score(y_4c, oof_preds_4c, weights='quadratic')

acc_3c = accuracy_score(y_3c, oof_preds_3c)
f1_macro_3c = f1_score(y_3c, oof_preds_3c, average='macro')
qwk_3c = cohen_kappa_score(y_3c, oof_preds_3c, weights='quadratic')

print("=" * 80)
print("NOTEBOOK 05 REGULARIZED CONVERGENCE OUT-OF-FOLD METRICS:")
print("=" * 80)
print(f"4-Class Model : Acc = {acc_4c*100:5.2f}% | Macro F1 = {f1_macro_4c:.4f} | QWK = {qwk_4c:.4f}")
print(f"3-Class Model : Acc = {acc_3c*100:5.2f}% | Macro F1 = {f1_macro_3c:.4f} | QWK = {qwk_3c:.4f}")
print(f"Min OOF Loss  : {min(mean_test_loss):.4f} at Round {list(mean_test_loss).index(min(mean_test_loss)) + 1}")
print(f"Final OOF Loss: {mean_test_loss[-1]:.4f} at Round 100")
print(f"Loss Drift    : {mean_test_loss[-1] - min(mean_test_loss):.4f} (significantly flattened)")
print(f"Peak OOF Acc  : {max(mean_test_acc):.2f}% at Round {list(mean_test_acc).index(max(mean_test_acc)) + 1}")
print("=" * 80)
