import json
import os
import sys
from pathlib import Path

# Add Thesis venv packages
sys.path.insert(0, r'c:\users\dani9\pycharmprojects\thesis\.venv\lib\site-packages')

nb_path = Path("03_ml_model_interpolated_xgboost.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Add Step 8 Markdown and Code cells if not already added
has_step8 = any("Step 8:" in "".join(c.get("source", [])) for c in nb["cells"])

if not has_step8:
    markdown_step8 = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 8: Training & Spatial Test Learning Curves (Loss & Accuracy Over Iterations)\n",
            "\n",
            "We track multi-class log-loss (`mlogloss`) and classification accuracy (`1 - merror`) across 100 boosting rounds on independent spatial training vs. spatial test holdout fields to monitor convergence and overfitting.\n"
        ]
    }
    
    code_step8 = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.model_selection import GroupShuffleSplit\n",
            "\n",
            "# Perform spatial 80/20 train/test split by Field_ID\n",
            "gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)\n",
            "train_idx, test_idx = next(gss.split(X, y_3c, groups=groups))\n",
            "\n",
            "X_tr, y_tr = X[train_idx], y_3c[train_idx]\n",
            "X_te, y_te = X[test_idx], y_3c[test_idx]\n",
            "\n",
            "# Train XGBoost tracking log-loss and classification error per round\n",
            "eval_model = xgb.XGBClassifier(\n",
            "    objective='multi:softprob',\n",
            "    num_class=3,\n",
            "    n_estimators=100,\n",
            "    max_depth=4,\n",
            "    learning_rate=0.05,\n",
            "    subsample=0.8,\n",
            "    colsample_bytree=0.8,\n",
            "    random_state=42,\n",
            "    eval_metric=['mlogloss', 'merror'],\n",
            "    n_jobs=-1\n",
            ")\n",
            "\n",
            "eval_model.fit(\n",
            "    X_tr, y_tr,\n",
            "    eval_set=[(X_tr, y_tr), (X_te, y_te)],\n",
            "    verbose=False\n",
            ")\n",
            "\n",
            "results = eval_model.evals_result()\n",
            "epochs = len(results['validation_0']['mlogloss'])\n",
            "x_axis = range(1, epochs + 1)\n",
            "\n",
            "train_loss = results['validation_0']['mlogloss']\n",
            "test_loss = results['validation_1']['mlogloss']\n",
            "\n",
            "train_acc = [1.0 - err for err in results['validation_0']['merror']]\n",
            "test_acc = [1.0 - err for err in results['validation_1']['merror']]\n",
            "\n",
            "# Generate publication-quality 300 DPI figure\n",
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)\n",
            "\n",
            "# Left Plot: Multiclass Log-Loss\n",
            "axes[0].plot(x_axis, train_loss, label='Train Log-Loss', color='#1f77b4', linewidth=2)\n",
            "axes[0].plot(x_axis, test_loss, label='Spatial Test Log-Loss', color='#d62728', linewidth=2, linestyle='--')\n",
            "axes[0].set_title('Multi-Class Log-Loss over Boosting Rounds', weight='bold')\n",
            "axes[0].set_xlabel('Boosting Iterations (Trees)')\n",
            "axes[0].set_ylabel('Multiclass Log-Loss')\n",
            "axes[0].grid(True, linestyle='--', alpha=0.5)\n",
            "axes[0].legend(loc='upper right')\n",
            "min_test_loss = min(test_loss)\n",
            "min_iter = test_loss.index(min_test_loss) + 1\n",
            "axes[0].annotate(f'Min Test Loss: {min_test_loss:.4f} (Round {min_iter})', \n",
            "                 xy=(min_iter, min_test_loss),\n",
            "                 xytext=(min_iter + 5, min_test_loss + 0.05),\n",
            "                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))\n",
            "\n",
            "# Right Plot: Classification Accuracy\n",
            "axes[1].plot(x_axis, [a * 100 for a in train_acc], label='Train Accuracy', color='#2ca02c', linewidth=2)\n",
            "axes[1].plot(x_axis, [a * 100 for a in test_acc], label='Spatial Test Accuracy', color='#ff7f0e', linewidth=2, linestyle='--')\n",
            "axes[1].set_title('Classification Accuracy (%) over Boosting Rounds', weight='bold')\n",
            "axes[1].set_xlabel('Boosting Iterations (Trees)')\n",
            "axes[1].set_ylabel('Accuracy (%)')\n",
            "axes[1].grid(True, linestyle='--', alpha=0.5)\n",
            "axes[1].legend(loc='lower right')\n",
            "max_test_acc = max(test_acc) * 100\n",
            "max_acc_iter = test_acc.index(max(test_acc)) + 1\n",
            "axes[1].annotate(f'Peak Test Acc: {max_test_acc:.1f}% (Round {max_acc_iter})', \n",
            "                 xy=(max_acc_iter, max_test_acc),\n",
            "                 xytext=(max_acc_iter - 35, max_test_acc - 5),\n",
            "                 arrowprops=dict(arrowstyle='->', color='black', lw=1.2))\n",
            "\n",
            "plt.tight_layout()\n",
            "lc_fig_path = os.path.join(VIZ_DIR, 'fig11_train_test_learning_curves.png')\n",
            "plt.savefig(lc_fig_path, dpi=300)\n",
            "plt.close()\n",
            "print(f\"Saved Learning Curves Figure to: {lc_fig_path}\")\n"
        ]
    }

    nb["cells"].append(markdown_step8)
    nb["cells"].append(code_step8)

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

print("Executing all notebook cells to run Step 8 and update outputs...", flush=True)

exec_globals = {
    '__name__': '__main__',
    'sys': sys,
    'os': os,
    'Path': Path
}

code_cell_idx = 1
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        code = ''.join(cell['source'])
        print(f'Running Cell {idx}...', end=' ', flush=True)
        exec(code, exec_globals)
        cell['execution_count'] = code_cell_idx
        code_cell_idx += 1
        print('DONE', flush=True)

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)

print('[SUCCESS] Learning curve cell added and executed cleanly!', flush=True)
