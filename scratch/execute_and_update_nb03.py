import os
import sys
import json
import nbformat
import numpy as np

sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

nb_path = "03_ml_model_interpolated_xgboost.ipynb"

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# 1. Update Cell 0 markdown table
cell_0_text = nb.cells[0].source
cell_0_text = cell_0_text.replace(
    "| **Model Convergence Analysis** | Out-of-fold metrics only | **Training vs. Spatial Test Learning Curves** tracking Multi-Class Log-Loss (`mlogloss`) and Accuracy (`1 - merror`) over 100 boosting rounds |",
    "| **Model Convergence Analysis** | Single holdout split | **38-Fold Averaged Spatial LOFO Learning Curves** tracking Multi-Class Log-Loss (`mlogloss`) and Accuracy (`1 - merror`) over 100 boosting rounds |"
)
nb.cells[0].source = cell_0_text

# 2. Update Cell 9 (Step 5 markdown) & Cell 10 (Step 5 code)
nb.cells[10].source = """logo = LeaveOneGroupOut()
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

print(f"Initiating 38-Fold Spatial LOFO loop across {len(np.unique(groups))} fields...")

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

print("Spatial LOFO Cross-Validation Complete for all 38 folds.")

# Assemble Out-Of-Fold predictions
df_oof_03 = df_wide_03[['Sample_ID', 'Field_ID', 'Point_ID', 'Era', 'lat', 'long', 'distance_from_border', 'Aleket_cnt', 'Aleket_grouped']].copy()
for c in range(4):
    df_oof_03[f'prob_class_{c}'] = oof_probs_4c[:, c]
df_oof_03['pred_class_4c'] = oof_preds_4c

for c in range(3):
    df_oof_03[f'prob_grouped_{c}'] = oof_probs_3c[:, c]
df_oof_03['pred_class_3c'] = oof_preds_3c

oof_03_path = os.path.join(CLEAN_TABLES_DIR, "xgboost_lofo_oof_predictions_03.csv")
df_oof_03.to_csv(oof_03_path, index=False)
print(f"Saved Out-Of-Fold Predictions to: {oof_03_path}")"""

# 3. Update Cell 15 (Step 8 markdown) & Cell 16 (Step 8 code)
nb.cells[15].source = """## Step 8: Training & Spatial Test Learning Curves (Averaged across 38 LOFO Folds)

We calculate and plot multi-class log-loss (`mlogloss`) and classification accuracy (`1 - merror`) across 100 boosting rounds averaged across all **38 spatial Leave-One-Field-Out (LOFO) folds** to evaluate model convergence and spatial generalization without single-split bias."""

nb.cells[16].source = """mean_train_loss = np.mean(lofo_train_losses, axis=0)
mean_test_loss = np.mean(lofo_test_losses, axis=0)
mean_train_acc = np.mean(lofo_train_accs, axis=0) * 100
mean_test_acc = np.mean(lofo_test_accs, axis=0) * 100

epochs = len(mean_train_loss)
x_axis = range(1, epochs + 1)

# Generate publication-quality figure inline
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

# Left Plot: Multiclass Log-Loss (Averaged across all 38 LOFO Folds)
axes[0].plot(x_axis, mean_train_loss, label='Mean Train Log-Loss', color='#1f77b4', linewidth=2)
axes[0].plot(x_axis, mean_test_loss, label='Mean Out-of-Fold (LOFO) Test Log-Loss', color='#d62728', linewidth=2, linestyle='--')
axes[0].set_title('Mean Multi-Class Log-Loss over Boosting Rounds (38 LOFO Folds)', weight='bold')
axes[0].set_xlabel('Boosting Iterations (Trees)')
axes[0].set_ylabel('Multiclass Log-Loss')
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend(loc='upper right')
min_test_loss = min(mean_test_loss)
min_iter = list(mean_test_loss).index(min_test_loss) + 1
axes[0].annotate(f'Min OOF Loss: {min_test_loss:.4f} (Round {min_iter})', 
                 xy=(min_iter, min_test_loss),
                 xytext=(min_iter + 5, min_test_loss + 0.05),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))

# Right Plot: Classification Accuracy (Averaged across all 38 LOFO Folds)
axes[1].plot(x_axis, mean_train_acc, label='Mean Train Accuracy', color='#2ca02c', linewidth=2)
axes[1].plot(x_axis, mean_test_acc, label='Mean Out-of-Fold (LOFO) Test Accuracy', color='#ff7f0e', linewidth=2, linestyle='--')
axes[1].set_title('Mean Accuracy (%) over Boosting Rounds (38 LOFO Folds)', weight='bold')
axes[1].set_xlabel('Boosting Iterations (Trees)')
axes[1].set_ylabel('Accuracy (%)')
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(loc='lower right')
max_test_acc = max(mean_test_acc)
max_acc_iter = list(mean_test_acc).index(max_test_acc) + 1
axes[1].annotate(f'Peak OOF Acc: {max_test_acc:.1f}% (Round {max_acc_iter})', 
                 xy=(max_acc_iter, max_test_acc),
                 xytext=(max_acc_iter - 35, max_test_acc - 5),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))

plt.tight_layout()
plt.show()"""

with open(nb_path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print("Updated 03_ml_model_interpolated_xgboost.ipynb structure successfully.")
