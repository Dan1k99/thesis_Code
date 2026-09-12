import os
import sys

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import LeaveOneGroupOut

df_wide_04 = pd.read_csv("clean_tables/multi_era_trajectory_features_border_filtered_wide.csv")

BASE_FEATURES = [
    'ndvi_norm', 'gndvi_norm', 'ndre_norm', 'green_red_ratio_norm',
    'ndvi_std', 'entropy', 'homogeneity', 'asm'
]
TRAJ_FEATURE_NAMES_04 = BASE_FEATURES + [
    c for c in df_wide_04.columns 
    if any(c.endswith(sfx) for sfx in ['_slope', '_delta'])
] + ['distance_from_border']

logo = LeaveOneGroupOut()
groups = df_wide_04['Field_ID'].values
X = df_wide_04[TRAJ_FEATURE_NAMES_04].values
y_3c = df_wide_04['Aleket_grouped'].values

train_losses = []
test_losses = []
train_accs = []
test_accs = []

print(f"Tracking learning curves across all {len(np.unique(groups))} LOFO folds...")

for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y_3c, groups=groups), start=1):
    X_train, y_train = X[train_idx], y_3c[train_idx]
    X_test, y_test = X[test_idx], y_3c[test_idx]
    
    clf = xgb.XGBClassifier(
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
    clf.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )
    
    results = clf.evals_result()
    train_losses.append(results['validation_0']['mlogloss'])
    test_losses.append(results['validation_1']['mlogloss'])
    train_accs.append([1.0 - err for err in results['validation_0']['merror']])
    test_accs.append([1.0 - err for err in results['validation_1']['merror']])

mean_train_loss = np.mean(train_losses, axis=0)
mean_test_loss = np.mean(test_losses, axis=0)
std_test_loss = np.std(test_losses, axis=0)

mean_train_acc = np.mean(train_accs, axis=0) * 100
mean_test_acc = np.mean(test_accs, axis=0) * 100
std_test_acc = np.std(test_accs, axis=0) * 100

min_loss_iter = np.argmin(mean_test_loss) + 1
min_loss_val = np.min(mean_test_loss)

max_acc_iter = np.argmax(mean_test_acc) + 1
max_acc_val = np.max(mean_test_acc)

print(f"\n24-Fold LOFO Mean Out-Of-Fold Results:")
print(f"Optimal Iteration for Min Test Loss: Round {min_loss_iter} (Loss: {min_loss_val:.4f})")
print(f"Optimal Iteration for Max Test Accuracy: Round {max_acc_iter} (Accuracy: {max_acc_val:.2f}%)")
