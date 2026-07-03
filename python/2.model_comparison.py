"""
This is classification task for Figure 3a (for model 1) and Figure 4c (for model 2).
This file is used to compare Model Performance based on different machine learning models by
AUC, Accuracy and other metrics.

"""

# For model 1
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# =====================
# 1. Read data
# =====================
data = pd.read_excel("..\\..\\Data\\use\\2.Model\\1.Model_comparision\\model1-processed_imputed.xlsx",
                     na_values=['..', '...', 'NA', 'N/A', ''])
data = data.apply(pd.to_numeric, errors='coerce').dropna()

print(data.dtypes)
data.info()
print(data.head())
print(data.shape)

y = data.iloc[:, 0].astype(int).values
X = data.iloc[:, 1:].values

print(y)
print(X)

n_classes = len(np.unique(y))
is_binary = n_classes == 2

print(f"👉 Detected {n_classes} classes | Binary: {is_binary}")

# =====================
# 2. defined models
# =====================
models = {
    "RF": RandomForestClassifier(random_state=42, class_weight="balanced"),
    "XGB": XGBClassifier(
        random_state=42,
        eval_metric="logloss" if is_binary else "mlogloss",
        objective="binary:logistic" if is_binary else "multi:softprob"
    ),
    "LGBM": LGBMClassifier(
        random_state=42,
        objective="binary" if is_binary else "multiclass",
        verbose=-1
    ),
    "GB": GradientBoostingClassifier(random_state=42),
    "Ada": AdaBoostClassifier(random_state=42,algorithm="SAMME"),
    "LR": LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")
}

param_grids = {
    "RF": {"classifier__n_estimators": [100, 200], "classifier__max_depth": [None, 10]},
    "XGB": {"classifier__n_estimators": [100, 200], "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.1]},
    "LGBM": {"classifier__n_estimators": [100, 200]},
    "GB": {"classifier__n_estimators": [100, 200]},
    "Ada": {"classifier__n_estimators": [50, 100]},
    "LR": {}
}

# =====================
# 3. cross validation
# =====================
outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

for name, model in models.items():
    print(f"\n▶ Running {name} ...")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])

    grid = GridSearchCV(
        pipeline,
        param_grids[name],
        cv=inner_cv,
        scoring="roc_auc_ovr" if not is_binary else "roc_auc",
        n_jobs=-1
    )

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)

        # =====================
        # 4. define metrics
        # =====================

        if is_binary:
            auc = roc_auc_score(y_test, y_proba[:, 1])
        else:
            auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_test, y_pred, average='macro', zero_division=0)

        results.append({
            "Model": name,
            "Fold": fold + 1,
            "AUC": auc,
            "Accuracy": acc,
            "F1": f1,
            "Precision": precision,
            "Recall": recall
        })

# =====================
# 5. output
# =====================
df_res = pd.DataFrame(results)

summary = df_res.groupby("Model")[["AUC","Accuracy","F1","Precision","Recall"]]\
    .agg(["mean","std"]).round(4)

print("\n===== model results =====")
print(summary)






"""
          AUC         Accuracy          ... Precision          Recall        
         mean     std     mean     std  ...      mean     std    mean     std
Model                                   ...                                  
Ada    0.7829  0.0186   0.7277  0.0104  ...    0.7474  0.0127  0.6935  0.0114
GB     0.8781  0.0153   0.7948  0.0120  ...    0.8032  0.0140  0.7742  0.0123
LGBM   0.9139  0.0115   0.8367  0.0144  ...    0.8371  0.0153  0.8256  0.0151
LR     0.7348  0.0214   0.6430  0.0202  ...    0.6404  0.0198  0.6438  0.0203
RF     0.9194  0.0121   0.8461  0.0130  ...    0.8487  0.0134  0.8339  0.0139
XGB    0.9041  0.0102   0.8269  0.0156  ...    0.8300  0.0182  0.8128  0.0153
"""


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 20
plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['legend.fontsize'] = 20
plt.rcParams['axes.linewidth'] = 1.2


# =====================
# Drawing parameters
# =====================

colors = [
    "#4C9A6A",  # RF green
    "#4E79A7",  # LGBM  blue
    "#E39C3F",  # XGB  orange
    "#9C9C9C",  # GB gray
    "#D66B6B",  # Ada red
    "#8C7DBA"   # LR purple
]

models = ['RF', 'LGBM', 'XGB', 'GB', 'Ada', 'LR']

metrics = ['AUC', 'Accuracy', 'Precision', 'Recall', 'F1']

x = np.arange(len(metrics))
width = 0.13

fig, ax = plt.subplots(figsize=(10, 7), dpi=300)

# Draw columns + error bars
for i, m in enumerate(models):
    mean_vals = [summary.loc[m, (met, 'mean')] for met in metrics]
    std_vals  = [summary.loc[m, (met, 'std')]  for met in metrics]
    ax.bar(x + i*width, mean_vals, width, label=m, color=colors[i], edgecolor='white', linewidth=0.8)
    ax.errorbar(x + i*width, mean_vals, yerr=std_vals, fmt='none', ecolor='black', capsize=4, linewidth=1.2)


for pos in [0.85, 1.85, 2.85, 3.85]:
    ax.axvline(x=pos, linestyle='--', color='gray', linewidth=1.5, alpha=0.8)


ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)

ax.spines[['top', 'right', 'left', 'bottom']].set_linewidth(1.2)


ax.set_xticks(x + width*2.5)
ax.set_xticklabels(metrics, fontsize=20, fontweight='medium')
ax.set_ylim(0.4, 1.0)
ax.set_yticks(np.arange(0.4, 1.01, 0.1))
ax.set_ylabel('Performance Score', fontsize=20, fontweight='medium')


ax.legend(ncol=2, loc='upper right', fontsize=20, frameon=True, edgecolor='gray')

plt.tight_layout()


plt.savefig("..\..\Results\Figures\model1_comparison_final.tiff", dpi=300, bbox_inches='tight', format='tiff')
plt.close()
print("✅ Figure is saved：model1_comparison_final.jpg")



# For model 2

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# =====================
# 1. read data
# =====================
data = pd.read_excel("..\\..\\Data\\use\\2.Model\\1.Model_comparision\\model2-processed_imputed.xlsx",
                     na_values=['..', '...', 'NA', 'N/A', ''])
data = data.apply(pd.to_numeric, errors='coerce').dropna()

y = data.iloc[:, 0].astype(int).values
X = data.iloc[:, 1:].values

n_classes = len(np.unique(y))
is_binary = n_classes == 2

print(f"👉 Detected {n_classes} classes | Binary: {is_binary}")

# =====================
# 2. define models
# =====================
models = {
    "RF": RandomForestClassifier(random_state=42, class_weight="balanced"),
    "XGB": XGBClassifier(
        random_state=42,
        eval_metric="logloss" if is_binary else "mlogloss",
        objective="binary:logistic" if is_binary else "multi:softprob"
    ),
    "LGBM": LGBMClassifier(
        random_state=42,
        objective="binary" if is_binary else "multiclass",
        verbose=-1
    ),
    "GB": GradientBoostingClassifier(random_state=42),
    "Ada": AdaBoostClassifier(random_state=42,algorithm="SAMME"),
    "LR": LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced")
}

param_grids = {
    "RF": {"classifier__n_estimators": [100, 200], "classifier__max_depth": [None, 10]},
    "XGB": {"classifier__n_estimators": [100, 200], "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.1]},
    "LGBM": {"classifier__n_estimators": [100, 200]},
    "GB": {"classifier__n_estimators": [100, 200]},
    "Ada": {"classifier__n_estimators": [50, 100]},
    "LR": {}
}

# =====================
# 3. cross validation
# =====================
outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

for name, model in models.items():
    print(f"\n▶ Running {name} ...")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", model)
    ])

    grid = GridSearchCV(
        pipeline,
        param_grids[name],
        cv=inner_cv,
        scoring="roc_auc_ovr" if not is_binary else "roc_auc",
        n_jobs=-1
    )

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)

        # =====================
        # 4. define evaluation metrics
        # =====================

        if is_binary:
            auc = roc_auc_score(y_test, y_proba[:, 1])
        else:
            auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_test, y_pred, average='macro', zero_division=0)

        results.append({
            "Model": name,
            "Fold": fold + 1,
            "AUC": auc,
            "Accuracy": acc,
            "F1": f1,
            "Precision": precision,
            "Recall": recall
        })

# =====================
# 5. output
# =====================
df_res = pd.DataFrame(results)

summary = df_res.groupby("Model")[["AUC","Accuracy","F1","Precision","Recall"]]\
    .agg(["mean","std"]).round(4)

print("\n===== model results =====")
print(summary)

"""
===== 🔥 统一模型对比结果 =====
          AUC         Accuracy          ... Precision          Recall        
         mean     std     mean     std  ...      mean     std    mean     std
Model                                   ...                                  
Ada    0.7438  0.0137   0.5480  0.0189  ...    0.4301  0.0789  0.4102  0.0209
GB     0.8364  0.0161   0.6411  0.0229  ...    0.6289  0.0449  0.5879  0.0429
LGBM   0.8411  0.0201   0.6414  0.0260  ...    0.6295  0.0448  0.5851  0.0389
LR     0.7474  0.0234   0.5182  0.0273  ...    0.4803  0.0221  0.5328  0.0411
RF     0.8385  0.0152   0.6392  0.0244  ...    0.6170  0.0421  0.6180  0.0328
XGB    0.8409  0.0158   0.6463  0.0181  ...    0.6332  0.0328  0.5892  0.0277

"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 20
plt.rcParams['axes.labelsize'] = 20
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['legend.fontsize'] = 20
plt.rcParams['axes.linewidth'] = 1.2



colors = [
    "#4C9F70",
    "#3C7DA6",
    "#E1812C",
    "#8E8E8E",
    "#C44E52",
    "#8172B2"
]

models = ['RF', 'LGBM', 'XGB', 'GB', 'Ada', 'LR']

metrics = ['AUC', 'Accuracy', 'Precision', 'Recall', 'F1']

x = np.arange(len(metrics))
width = 0.13

fig, ax = plt.subplots(figsize=(10, 7), dpi=300)


for i, m in enumerate(models):
    mean_vals = [summary.loc[m, (met, 'mean')] for met in metrics]
    std_vals  = [summary.loc[m, (met, 'std')]  for met in metrics]
    ax.bar(x + i*width, mean_vals, width, label=m, color=colors[i], edgecolor='white', linewidth=0.8)
    ax.errorbar(x + i*width, mean_vals, yerr=std_vals, fmt='none', ecolor='black', capsize=4, linewidth=1.2)


for pos in [0.85, 1.85, 2.85, 3.85]:
    ax.axvline(x=pos, linestyle='--', color='gray', linewidth=1.5, alpha=0.8)


ax.spines['top'].set_visible(True)
ax.spines['right'].set_visible(True)
# 统一边框粗细
ax.spines[['top', 'right', 'left', 'bottom']].set_linewidth(1.2)


ax.set_xticks(x + width*2.5)
ax.set_xticklabels(metrics, fontsize=20, fontweight='medium')
ax.set_ylim(0.4, 1.0)
ax.set_yticks(np.arange(0.4, 1.01, 0.1))
ax.set_ylabel('Performance Score', fontsize=20, fontweight='medium')



ax.legend(ncol=2, loc='upper right', fontsize=20, frameon=True, edgecolor='gray')

plt.tight_layout()


plt.savefig("..\..\Results\Figures\model2_comparison_final.tiff", dpi=300, bbox_inches='tight', format='tiff')
plt.close()


print("✅ Figure 4c is saved：model2_comparison_final.jpg")

