"""
This file is used to describe Figure 4d and 4e
(4d) driving mechanism of stage choice in mining FDI for MSP country
(4e) driving mechanism of stage choice in mining FDI for non-MSP country

Note:
In the previous model comparison, the grid search cv and 10-fold methods did not yield a unique optimal parameter.
Besides, the sets of explanatory variables for MSP and non-MSP data files are inherently different.
Therefore, we retrained and tuned the parameters using each group dataset.


Research setting:
The target variable "Development Stage" is an ordered four-level outcome:
    0 = inactive
    1 = exploration
    2 = development
    3 = production

The four stages are imbalanced, and MSP / non-MSP datasets may contain different
predictor sets. Therefore:
1. MSP and non-MSP each use all predictors available in their own data file.
2. Each group is tuned separately with GridSearchCV.
3. Both groups use exactly the same parameter grid, cross-validation design,
   scoring metrics, class-imbalance treatment, random seed, and tie-breaking rules.
4. The final hyperparameters are allowed to differ between groups.

"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib import rcParams
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    mean_absolute_error,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


# ============================================================
# 0. Paths and global settings
# ============================================================
MSP_DATA = Path(
    "../../Data/use/2.Model/3.Model2_difference_preference/msp_filtered_data.xlsx"
)
NON_MSP_DATA = Path(
    "../../Data/use/2.Model/3.Model2_difference_preference/nonmsp_filtered_data.xlsx"
)

RESULT_DIR = Path("../../Results/Figures")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "Development Stage"
STAGE_VALUES = np.array([0, 1, 2, 3], dtype=int)
STAGE_NAMES = {
    0: "inactive",
    1: "exploration",
    2: "development",
    3: "production",
}

TOP_N = 14
RANDOM_STATE = 42
N_SPLITS = 5
GRID_N_JOBS = -1
FINAL_RF_N_JOBS = -1

# The grid contains both parameter settings used in the previous regression code:
# MSP: n_estimators=200, max_depth=None
# non-MSP: n_estimators=1000, max_depth=5
# Both groups search the same space, but may select different best combinations.
RF_PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10],
}

# Fixed settings shared by all threshold forests and both groups.
# During GridSearchCV, each RF uses one CPU to avoid nested parallel oversubscription.
RF_FIXED_PARAMS_GRID = {
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 1.0,
    "bootstrap": True,
    "class_weight": "balanced_subsample",
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
}

rcParams.update({
    "font.family": "Arial",
    "font.size": 20,
    "ytick.color": "black",
    "xtick.color": "black",
})


# ============================================================
# 1. Ordinal random-forest estimator
# ============================================================
class OrdinalRandomForestClassifier(BaseEstimator, ClassifierMixin):
    """
    Cumulative-threshold ordinal classifier based on random forests.

    For four ordered labels 0, 1, 2, 3, the estimator fits three binary RFs for
    Y > 0, Y > 1, and Y > 2. The continuous ordinal score is the sum of these
    cumulative probabilities and lies between 0 and 3.

    Parameters are deliberately exposed in sklearn style so GridSearchCV can
    tune this estimator directly.
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=1.0,
        bootstrap: bool = True,
        class_weight="balanced_subsample",
        random_state: Optional[int] = 42,
        n_jobs: Optional[int] = 1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _make_threshold_model(self, threshold_index: int):
        if self.random_state is None:
            threshold_seed = None
        else:
            threshold_seed = int(self.random_state) + int(threshold_index)

        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            class_weight=self.class_weight,
            random_state=threshold_seed,
            n_jobs=self.n_jobs,
        )

    def fit(self, X, y):
        feature_names = None
        if isinstance(X, pd.DataFrame):
            feature_names = np.asarray(X.columns, dtype=object)

        X_checked, y_checked = check_X_y(
            X,
            y,
            dtype=float,
        )
        y_checked = np.asarray(y_checked, dtype=int)

        observed_classes = np.unique(y_checked)
        if not np.array_equal(observed_classes, STAGE_VALUES):
            raise ValueError(
                "OrdinalRandomForestClassifier requires all four target labels "
                f"[0, 1, 2, 3]. Observed labels: {observed_classes.tolist()}"
            )

        self.classes_ = STAGE_VALUES.copy()
        self.thresholds_ = np.array([0, 1, 2], dtype=int)
        self.n_features_in_ = X_checked.shape[1]
        if feature_names is not None:
            self.feature_names_in_ = feature_names

        self.threshold_models_: List[RandomForestClassifier] = []
        for threshold_index, threshold in enumerate(self.thresholds_):
            y_binary = (y_checked > threshold).astype(int)
            if np.unique(y_binary).size != 2:
                raise ValueError(
                    f"Threshold Y > {threshold} does not contain both binary classes."
                )

            model = self._make_threshold_model(threshold_index)
            model.fit(X_checked, y_binary)
            self.threshold_models_.append(model)

        return self

    def _validate_X_for_prediction(self, X):
        check_is_fitted(self, attributes=["threshold_models_", "classes_"])
        X_checked = check_array(
            X,
            dtype=float,
        )
        if X_checked.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X_checked.shape[1]}."
            )
        return X_checked

    def predict_cumulative_proba(self, X):
        """Return raw probabilities [P(Y>0), P(Y>1), P(Y>2)]."""
        X_checked = self._validate_X_for_prediction(X)
        cumulative = np.column_stack([
            model.predict_proba(X_checked)[:, 1]
            for model in self.threshold_models_
        ])
        return np.clip(cumulative, 0.0, 1.0)

    def predict_expected_stage(self, X):
        """Return the ordinal expected-stage score in the interval [0, 3]."""
        cumulative = self.predict_cumulative_proba(X)
        return np.clip(cumulative.sum(axis=1), 0.0, 3.0)

    def predict_proba(self, X):
        """
        Return valid four-class probabilities.

        Independently fitted cumulative models can occasionally violate
        P(Y>0) >= P(Y>1) >= P(Y>2). For class-probability reporting only, the
        sequence is projected to a non-increasing sequence by a cumulative
        minimum. SHAP and expected-stage scoring use the raw cumulative sum so
        their additive identity is preserved exactly.
        """
        cumulative_raw = self.predict_cumulative_proba(X)
        cumulative = np.minimum.accumulate(cumulative_raw, axis=1)

        probabilities = np.column_stack([
            1.0 - cumulative[:, 0],
            cumulative[:, 0] - cumulative[:, 1],
            cumulative[:, 1] - cumulative[:, 2],
            cumulative[:, 2],
        ])
        probabilities = np.clip(probabilities, 0.0, 1.0)
        row_sums = probabilities.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        return probabilities / row_sums

    def predict(self, X):
        """
        Predict the nearest ordered stage from the expected-stage score.

        Using the expected stage preserves the ordinal distance between classes:
        predicting 3 instead of 0 is penalized more than predicting 1 instead of 0.
        """
        expected_stage = self.predict_expected_stage(X)
        return np.clip(np.rint(expected_stage), 0, 3).astype(int)


# ============================================================
# 2. Data reading and validation
# ============================================================
def load_group_data(
    data_path: Path,
    group_name: str,
    target_col: str = TARGET_COL,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Read one group. Each group automatically uses its own predictor set.
    No feature-name matching is imposed between MSP and non-MSP.
    """
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cannot find {group_name} data file: {data_path.resolve()}"
        )

    data = pd.read_excel(
        data_path,
        na_values=["..", "...", "NA", "N/A", ""],
    )
    data.columns = data.columns.astype(str).str.strip()

    if data.columns.duplicated().any():
        duplicated = data.columns[data.columns.duplicated()].tolist()
        raise ValueError(f"{group_name} contains duplicated columns: {duplicated}")

    if target_col in data.columns:
        y_raw = data[target_col]
        X_raw = data.drop(columns=[target_col])
        actual_target_col = target_col
    else:
        if data.shape[1] < 2:
            raise ValueError(
                f"{group_name} requires at least one target and one predictor column."
            )
        actual_target_col = str(data.columns[0])
        y_raw = data.iloc[:, 0]
        X_raw = data.iloc[:, 1:]
        print(
            f"[Warning] Target column '{target_col}' was not found in {group_name}; "
            f"the first column '{actual_target_col}' is used as the target."
        )

    if X_raw.shape[1] == 0:
        raise ValueError(f"{group_name} has no predictor columns.")

    y_numeric = pd.to_numeric(y_raw, errors="coerce")
    X_numeric = X_raw.apply(pd.to_numeric, errors="coerce")

    combined = pd.concat(
        [y_numeric.rename(actual_target_col), X_numeric],
        axis=1,
    )

    rows_before = len(combined)
    combined = combined.dropna(axis=0, how="any").copy()
    rows_after = len(combined)

    if rows_after == 0:
        raise ValueError(
            f"{group_name} has no observations after numeric conversion and NA removal."
        )
    if rows_after < rows_before:
        print(
            f"[Info] {group_name}: removed {rows_before - rows_after} rows "
            "containing missing or non-numeric values."
        )

    y_float = combined.iloc[:, 0].to_numpy(dtype=float)
    if not np.all(np.isclose(y_float, np.rint(y_float))):
        raise ValueError(
            f"{group_name} target must contain integer stage labels 0, 1, 2, 3."
        )

    y = pd.Series(
        np.rint(y_float).astype(int),
        index=combined.index,
        name=actual_target_col,
    )
    X = combined.iloc[:, 1:].copy()

    observed_classes = np.sort(y.unique())
    if not np.array_equal(observed_classes, STAGE_VALUES):
        raise ValueError(
            f"{group_name} must contain all four stages [0, 1, 2, 3]. "
            f"Observed stages: {observed_classes.tolist()}"
        )

    class_counts = y.value_counts().sort_index()
    min_class_count = int(class_counts.min())
    if min_class_count < N_SPLITS:
        raise ValueError(
            f"{group_name}'s rarest stage has only {min_class_count} observations, "
            f"which is insufficient for {N_SPLITS}-fold StratifiedKFold."
        )

    distribution = pd.DataFrame({
        "stage": STAGE_VALUES,
        "stage_name": [STAGE_NAMES[value] for value in STAGE_VALUES],
        "count": [int(class_counts.loc[value]) for value in STAGE_VALUES],
    })
    distribution["percent"] = (
        distribution["count"] / distribution["count"].sum() * 100
    )

    print("\n" + "=" * 78)
    print(f"Group: {group_name}")
    print(f"File: {data_path}")
    print(f"Target: {actual_target_col}")
    print(f"Samples after cleaning: {len(X)}")
    print(f"Number of predictors: {X.shape[1]}")
    print("Stage mapping:")
    for stage, stage_name in STAGE_NAMES.items():
        print(f"  {stage} = {stage_name}")
    print("Stage distribution:")
    print(distribution.to_string(index=False, formatters={"percent": "{:.2f}".format}))
    print("Predictors:")
    print(X.columns.tolist())

    return X, y


# ============================================================
# 3. Ordinal scoring functions for GridSearchCV
# ============================================================
def ordinal_expected_stage_mae_scorer(estimator, X, y) -> float:
    """Higher is better: negative MAE of the continuous expected stage."""
    expected_stage = estimator.predict_expected_stage(X)
    return -float(mean_absolute_error(y, expected_stage))


def quadratic_weighted_kappa_scorer(estimator, X, y) -> float:
    """Quadratic weighted kappa for ordered hard-stage predictions."""
    y_pred = estimator.predict(X)
    score = cohen_kappa_score(
        y,
        y_pred,
        labels=STAGE_VALUES.tolist(),
        weights="quadratic",
    )
    if np.isnan(score):
        return -1.0
    return float(score)


def ordinal_accuracy_scorer(estimator, X, y) -> float:
    """Exact four-stage classification accuracy."""
    return float(accuracy_score(y, estimator.predict(X)))


# ============================================================
# 4. Group-specific GridSearchCV
# ============================================================
def _depth_for_sort(value):
    """Tie-break helper: shallower finite depth is preferred to unlimited depth."""
    if value is None or pd.isna(value):
        return np.inf
    return float(value)


def select_group_ordinal_rf_params(
    X: pd.DataFrame,
    y: pd.Series,
    group_name: str,
    tie_tolerance: float = 1e-12,
) -> Tuple[Dict, Dict[str, float]]:
    """
    Tune one group using an identical ordinal search procedure.

    Primary selection metric:
        minimum mean CV MAE of expected stage (implemented as maximum negative MAE)

    Tie-breaks:
        1. higher quadratic weighted kappa;
        2. higher exact accuracy;
        3. shallower max_depth;
        4. fewer trees.
    """
    print("\n" + "=" * 78)
    print(f"Selecting ordinal RF parameters for {group_name} ...")
    print("Shared parameter grid:")
    print(RF_PARAM_GRID)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    base_estimator = OrdinalRandomForestClassifier(**RF_FIXED_PARAMS_GRID)

    grid_search = GridSearchCV(
        estimator=base_estimator,
        param_grid=RF_PARAM_GRID,
        scoring={
            "neg_ordinal_mae": ordinal_expected_stage_mae_scorer,
            "qwk": quadratic_weighted_kappa_scorer,
            "accuracy": ordinal_accuracy_scorer,
        },
        refit=False,
        cv=cv,
        n_jobs=GRID_N_JOBS,
        return_train_score=True,
        error_score="raise",
    )
    grid_search.fit(X, y)

    cv_results = pd.DataFrame(grid_search.cv_results_)
    best_neg_mae = float(cv_results["mean_test_neg_ordinal_mae"].max())

    tied = cv_results.loc[
        np.isclose(
            cv_results["mean_test_neg_ordinal_mae"],
            best_neg_mae,
            rtol=0.0,
            atol=tie_tolerance,
        )
    ].copy()

    tied["_depth_sort"] = tied["param_max_depth"].map(_depth_for_sort)
    tied["_trees_sort"] = tied["param_n_estimators"].astype(int)
    tied = tied.sort_values(
        [
            "mean_test_qwk",
            "mean_test_accuracy",
            "_depth_sort",
            "_trees_sort",
        ],
        ascending=[False, False, True, True],
    )

    selected_row = tied.iloc[0]
    selected_tuned_params = dict(selected_row["params"])

    final_params = RF_FIXED_PARAMS_GRID.copy()
    final_params.update(selected_tuned_params)
    final_params["n_jobs"] = FINAL_RF_N_JOBS

    selected_metrics = {
        "mean_cv_ordinal_mae": -float(selected_row["mean_test_neg_ordinal_mae"]),
        "std_cv_ordinal_mae": float(selected_row["std_test_neg_ordinal_mae"]),
        "mean_cv_qwk": float(selected_row["mean_test_qwk"]),
        "std_cv_qwk": float(selected_row["std_test_qwk"]),
        "mean_cv_accuracy": float(selected_row["mean_test_accuracy"]),
        "std_cv_accuracy": float(selected_row["std_test_accuracy"]),
    }

    printable_results = cv_results.loc[:, [
        "params",
        "mean_test_neg_ordinal_mae",
        "std_test_neg_ordinal_mae",
        "mean_test_qwk",
        "std_test_qwk",
        "mean_test_accuracy",
        "std_test_accuracy",
    ]].copy()
    printable_results["mean_test_ordinal_mae"] = (
        -printable_results["mean_test_neg_ordinal_mae"]
    )
    printable_results = printable_results.sort_values(
        ["mean_test_ordinal_mae", "mean_test_qwk", "mean_test_accuracy"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    print(f"{group_name} number of tied best-MAE combinations: {len(tied)}")
    print(f"{group_name} selected parameters:")
    print(final_params)
    print(f"{group_name} selected 5-fold CV metrics:")
    for metric_name, metric_value in selected_metrics.items():
        print(f"  {metric_name}: {metric_value:.6f}")

    print(f"\n{group_name} complete GridSearchCV results:")
    columns_to_print = [
        "params",
        "mean_test_ordinal_mae",
        "std_test_neg_ordinal_mae",
        "mean_test_qwk",
        "std_test_qwk",
        "mean_test_accuracy",
        "std_test_accuracy",
    ]
    with pd.option_context(
        "display.max_colwidth", None,
        "display.max_columns", None,
        "display.width", 220,
    ):
        print(printable_results[columns_to_print].to_string(index=False))

    return final_params, selected_metrics


# ============================================================
# 5. SHAP helpers for threshold random forests
# ============================================================
def get_binary_positive_class_shap_values(
    explainer,
    X,
) -> np.ndarray:
    """Return positive-class SHAP values across old and new SHAP formats."""
    try:
        raw_values = explainer.shap_values(X, check_additivity=False)
    except TypeError:
        raw_values = explainer.shap_values(X)

    if isinstance(raw_values, list):
        if len(raw_values) == 2:
            return np.asarray(raw_values[1], dtype=float)
        if len(raw_values) == 1:
            return np.asarray(raw_values[0], dtype=float)
        raise ValueError(f"Unexpected SHAP list length: {len(raw_values)}")

    raw_values = np.asarray(raw_values, dtype=float)
    if raw_values.ndim == 2:
        return raw_values
    if raw_values.ndim == 3:
        if raw_values.shape[2] == 2:
            return raw_values[:, :, 1]
        if raw_values.shape[0] == 2:
            return raw_values[1, :, :]

    raise ValueError(f"Unexpected binary SHAP shape: {raw_values.shape}")


def get_binary_positive_expected_value(explainer) -> float:
    """Return TreeExplainer's expected value for binary class 1."""
    expected = np.asarray(explainer.expected_value, dtype=float)
    if expected.ndim == 0:
        return float(expected)
    expected = expected.reshape(-1)
    if expected.size == 2:
        return float(expected[1])
    if expected.size == 1:
        return float(expected[0])
    raise ValueError(f"Unexpected SHAP expected-value shape: {expected.shape}")


def calculate_expected_stage_shap(
    ordinal_model: OrdinalRandomForestClassifier,
    X: pd.DataFrame,
) -> Tuple[np.ndarray, float]:
    """
    Sum SHAP values from P(Y>0), P(Y>1), and P(Y>2).

    The sum explains the raw expected-stage score exactly:
        E(Y|X) = P(Y>0|X) + P(Y>1|X) + P(Y>2|X)
    """
    check_is_fitted(ordinal_model, attributes=["threshold_models_"])
    X_array = X.to_numpy(dtype=float)

    threshold_shap_values: List[np.ndarray] = []
    threshold_base_values: List[float] = []

    for threshold, threshold_model in zip(
        ordinal_model.thresholds_,
        ordinal_model.threshold_models_,
    ):
        explainer = shap.TreeExplainer(threshold_model)
        positive_shap = get_binary_positive_class_shap_values(
            explainer,
            X_array,
        )
        positive_base = get_binary_positive_expected_value(explainer)

        if positive_shap.shape != X.shape:
            raise ValueError(
                f"Threshold Y>{threshold} SHAP shape {positive_shap.shape} "
                f"does not match X shape {X.shape}."
            )

        threshold_shap_values.append(positive_shap)
        threshold_base_values.append(positive_base)

    expected_stage_shap = np.sum(threshold_shap_values, axis=0)
    expected_stage_base = float(np.sum(threshold_base_values))

    # Verify additive reconstruction against the same raw expected-stage score.
    expected_stage_prediction = ordinal_model.predict_expected_stage(X_array)
    reconstructed = expected_stage_base + expected_stage_shap.sum(axis=1)
    max_additivity_error = float(
        np.max(np.abs(reconstructed - expected_stage_prediction))
    )
    print(
        "Maximum SHAP additivity error for expected-stage score: "
        f"{max_additivity_error:.10f}"
    )

    return expected_stage_shap, expected_stage_base


# ============================================================
# 6. Fit final ordinal model and draw SHAP figure
# ============================================================
def fit_and_plot_group_shap(
    X: pd.DataFrame,
    y: pd.Series,
    group_name: str,
    output_prefix: str,
    bar_xlabel: str,
    final_params: Dict,
    top_n: int = TOP_N,
) -> Dict:
    """Fit one group's final ordinal RF and save its combined SHAP figure."""
    final_model = OrdinalRandomForestClassifier(**final_params)
    final_model.fit(X, y)

    expected_stage = final_model.predict_expected_stage(X)
    y_pred = final_model.predict(X)

    train_mae = float(mean_absolute_error(y, expected_stage))
    train_qwk = float(cohen_kappa_score(
        y,
        y_pred,
        labels=STAGE_VALUES.tolist(),
        weights="quadratic",
    ))
    train_accuracy = float(accuracy_score(y, y_pred))

    print("\n" + "-" * 78)
    print(f"{group_name} final ordinal RF parameters used for SHAP:")
    print(final_params)
    print(f"{group_name} full-data expected-stage MAE: {train_mae:.6f}")
    print(f"{group_name} full-data quadratic weighted kappa: {train_qwk:.6f}")
    print(f"{group_name} full-data exact accuracy: {train_accuracy:.6f}")
    print(f"{group_name} full-data confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y, y_pred, labels=STAGE_VALUES))

    shap_values, shap_base_value = calculate_expected_stage_shap(
        final_model,
        X,
    )
    print(f"Expected-stage SHAP base value: {shap_base_value:.6f}")

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    total_mean_abs_shap = float(mean_abs_shap.sum())
    if np.isclose(total_mean_abs_shap, 0.0):
        share_of_total = np.zeros_like(mean_abs_shap)
    else:
        share_of_total = mean_abs_shap / total_mean_abs_shap * 100.0

    shap_df = (
        pd.DataFrame({
            "feature": X.columns,
            "mean_abs_shap": mean_abs_shap,
            "share_of_total_percent": share_of_total,
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    actual_top_n = min(int(top_n), X.shape[1])
    shap_df_top = shap_df.head(actual_top_n).copy()

    top_features = shap_df_top["feature"].tolist()
    mean_shap_top = shap_df_top["mean_abs_shap"].to_numpy(dtype=float)
    percentage_top = shap_df_top["share_of_total_percent"].to_numpy(dtype=float)

    feature_to_index = {
        feature: index for index, feature in enumerate(X.columns)
    }
    top_indices = [feature_to_index[feature] for feature in top_features]

    X_top = X.loc[:, top_features]
    shap_values_top = shap_values[:, top_indices]

    print(f"\n{group_name} complete expected-stage SHAP importance ranking:")
    with pd.option_context(
        "display.max_rows", None,
        "display.max_colwidth", None,
        "display.width", 170,
    ):
        print(shap_df.to_string(index=False))

    print(f"\n{group_name} Top {actual_top_n} features shown in the figure:")
    print(shap_df_top.to_string(index=False))

    # -------------------------
    # Combined beeswarm + mean(|SHAP|) bar
    # -------------------------
    n_features = len(top_features)
    y_pos = np.arange(n_features)[::-1]

    fig = plt.figure(figsize=(16, 9), dpi=500)
    ax_sw = fig.add_axes([0.30, 0.14, 0.65, 0.78])
    ax_bar = ax_sw.twiny()
    ax_txt = fig.add_axes(ax_sw.get_position(), frameon=False)

    ax_bar.set_zorder(0)
    ax_sw.set_zorder(1)
    ax_txt.set_zorder(2)
    ax_sw.patch.set_alpha(0)
    ax_txt.patch.set_alpha(0)

    explanation = shap.Explanation(
        values=shap_values_top,
        base_values=np.full(X_top.shape[0], shap_base_value),
        data=X_top.to_numpy(dtype=float),
        feature_names=top_features,
    )

    shap.plots.beeswarm(
        explanation,
        ax=ax_sw,
        show=False,
        plot_size=None,
        max_display=actual_top_n,
    )

    max_abs_shap = float(np.abs(shap_values_top).max())
    max_abs_shap = max(max_abs_shap, 1e-12)
    left_pad = max(max_abs_shap * 0.08, 0.015)

    ax_sw.set_xlim(-max_abs_shap - left_pad, max_abs_shap)
    ax_sw.set_xlabel(
        "SHAP value (expected development stage)",
        fontsize=20,
        color="black",
    )
    ax_sw.set_yticks(y_pos)
    ax_sw.set_yticklabels(top_features, fontsize=20, color="black")
    ax_sw.tick_params(axis="x", labelsize=20, colors="black")
    ax_sw.tick_params(axis="y", labelsize=20, colors="black")

    # Adjust the colorbar generated by SHAP.
    for axis in fig.axes:
        if axis not in [ax_sw, ax_bar, ax_txt]:
            axis.tick_params(labelsize=20, colors="black")
            axis.set_ylabel(axis.get_ylabel(), fontsize=20, color="black")

    ax_bar.barh(
        y=y_pos,
        width=mean_shap_top,
        height=0.6,
        color="#f4a3a3",
        alpha=0.45,
        edgecolor="none",
    )

    max_mean_shap = float(mean_shap_top.max())
    xlim_bar = max(max_mean_shap * 1.15, 1e-12)
    xticks = np.linspace(0.0, xlim_bar, 5)

    ax_bar.set_xlim(0.0, xlim_bar)
    ax_bar.set_xticks(xticks)
    ax_bar.set_xticklabels(
        [f"{value:.3f}" for value in xticks],
        fontsize=20,
        color="black",
    )
    ax_bar.set_xlabel(bar_xlabel, fontsize=20, color="black")
    ax_bar.tick_params(axis="x", labelsize=20, colors="black")

    ax_txt.set_xlim(ax_sw.get_xlim())
    ax_txt.set_ylim(ax_sw.get_ylim())
    ax_txt.set_xticks([])
    ax_txt.set_yticks([])

    label_x = -max_abs_shap - left_pad * 0.9
    for index, (value, percentage) in enumerate(
        zip(mean_shap_top, percentage_top)
    ):
        ax_txt.text(
            x=label_x,
            y=y_pos[index],
            s=f"{value:.3f} ({percentage:.1f}%)",
            va="center",
            ha="left",
            fontsize=16,
            color="black",
            transform=ax_txt.transData,
        )

    for axis in [ax_sw, ax_bar]:
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(1.2)

    for spine in ax_txt.spines.values():
        spine.set_visible(False)

    figure_path = RESULT_DIR / f"{output_prefix}_SHAP_combined.jpg"
    fig.savefig(
        figure_path,
        dpi=500,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\n{group_name} SHAP figure saved to: {figure_path}")

    return {
        "group": group_name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_estimators": int(final_model.n_estimators),
        "max_depth": final_model.max_depth,
        "class_weight": str(final_model.class_weight),
        "cv_or_train": "final full-data model",
        "full_data_mae": train_mae,
        "full_data_qwk": train_qwk,
        "full_data_accuracy": train_accuracy,
    }


# ============================================================
# 7. Complete workflow for one group
# ============================================================
def run_group_analysis(
    data_path: Path,
    group_name: str,
    output_prefix: str,
    bar_xlabel: str,
) -> Dict:
    """Read data -> tune ordinal RF -> fit final model -> draw SHAP."""
    X, y = load_group_data(
        data_path=data_path,
        group_name=group_name,
        target_col=TARGET_COL,
    )

    best_params, cv_metrics = select_group_ordinal_rf_params(
        X=X,
        y=y,
        group_name=group_name,
    )

    summary = fit_and_plot_group_shap(
        X=X,
        y=y,
        group_name=group_name,
        output_prefix=output_prefix,
        bar_xlabel=bar_xlabel,
        final_params=best_params,
        top_n=TOP_N,
    )
    summary.update(cv_metrics)
    return summary


# ============================================================
# 8. Main program
# ============================================================
def main():
    msp_summary = run_group_analysis(
        data_path=MSP_DATA,
        group_name="MSP",
        output_prefix="model2_MSP",
        bar_xlabel="MSP Country\nMean (|SHAP| value)",
    )

    non_msp_summary = run_group_analysis(
        data_path=NON_MSP_DATA,
        group_name="Non-MSP",
        output_prefix="model2_nonMSP",
        bar_xlabel="Non-MSP Country\nMean (|SHAP| value)",
    )

    summary_df = pd.DataFrame([msp_summary, non_msp_summary])

    print("\n" + "=" * 78)
    print("All Model 2 ordinal RF-SHAP analyses are complete.")
    print("MSP and non-MSP used their own predictor sets and were tuned separately.")
    print("Both groups used the same parameter grid, CV design, ordinal scoring rules,")
    print("class-imbalance treatment, random seed, and tie-breaking procedure.")
    print("Only the two SHAP figures were saved; no CSV or JSON files were generated.")
    print("\nFinal Model 2 summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
