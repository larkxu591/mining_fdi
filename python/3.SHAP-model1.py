"""
This file is used to describe Figure 3b and 3c
(3b) driving mechanism of outward FDI for MSP country
(3c) driving mechanism of outward FDI for non-MSP country

Note:
In the previous model comparison, the grid search cv and 10-fold methods did not yield a unique optimal parameter.
Besides, the sets of explanatory variables for MSP and non-MSP data files are inherently different.
Therefore, we retrained and tuned the parameters using each group dataset without using the optimal parameters from the previous step.

Method Principles:
1. MSP uses all its explanatory variables for GridSearchCV and obtains the optimal RF parameters for MSP.
2. non-MSP uses all its explanatory variables for GridSearchCV and obtains the optimal RF parameters for non-MSP.
3. The two groups can obtain different optimal parameters because the samples, class proportions, and feature spaces may all be different.
4. The final SHAP values come from RF models re-fitted on the complete data of each group using the optimal parameters of that group.

"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib import rcParams
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# 0. Paths and Global Settings
# ============================================================
MSP_DATA = Path(
    "../../Data/use/2.Model/2.Model1_FDI_motivation/msp_filtered_data.xlsx"
)
NON_MSP_DATA = Path(
    "../../Data/use/2.Model/2.Model1_FDI_motivation/nonmsp_filtered_data.xlsx"
)

RESULT_DIR = Path("../../Results/Figures")
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "country_is_FDI"
TOP_N = 12
RANDOM_STATE = 42
N_JOBS = -1
N_SPLITS = 5

# Consistent with the search range of RF in model_comparison.py.

RF_PARAM_GRID = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 10],
}

RF_FIXED_PARAMS = {
    "random_state": RANDOM_STATE,
    "class_weight": "balanced",
    "n_jobs": N_JOBS,
}

rcParams.update({
    "font.family": "Arial",
    "font.size": 20,
    "ytick.color": "black",
    "xtick.color": "black",
})


# ============================================================
# 1. Data reading and verification
# ============================================================
def load_group_data(
    data_path: Path,
    group_name: str,
    target_col: str = TARGET_COL,
):

    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"can not find {group_name} file：{data_path.resolve()}")

    data = pd.read_excel(
        data_path,
        na_values=["..", "...", "NA", "N/A", ""],
    )


    data.columns = data.columns.astype(str).str.strip()

    if data.columns.duplicated().any():
        duplicated = data.columns[data.columns.duplicated()].tolist()
        raise ValueError(f"{group_name}  data has duplicate column names.：{duplicated}")

    if target_col in data.columns:
        y_raw = data[target_col]
        X_raw = data.drop(columns=[target_col])
        actual_target_col = target_col
    else:
        if data.shape[1] < 2:
            raise ValueError(f"{group_name} data must have at least one column for the target variable and one column for the features.")

        actual_target_col = data.columns[0]
        y_raw = data.iloc[:, 0]
        X_raw = data.iloc[:, 1:]
        print(
            f"[Warning] {group_name} target column not found '{target_col}'，"
            f"The first column '{actual_target_col}' is the target。"
        )

    if X_raw.shape[1] == 0:
        raise ValueError(f"{group_name} no validated explaining variable")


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
            f"{group_name} data is converting into numerical values and deleting the missing values, there were no remaining samples."
        )

    if rows_after < rows_before:
        print(
            f"[Info] {group_name} missing values or non-numeric content in the target variable/feature，"
            f"delete {rows_before - rows_after} column."
        )

    y = combined.iloc[:, 0].astype(int)
    X = combined.iloc[:, 1:].copy()

    unique_classes = sorted(y.unique().tolist())
    if unique_classes != [0, 1]:
        raise ValueError(
            f"{group_name} required 0/1，"
            f"real type is：{unique_classes}"
        )

    class_counts = y.value_counts().sort_index()
    min_class_count = int(class_counts.min())
    if min_class_count < N_SPLITS:
        raise ValueError(
            f"{group_name} the least type only has  {min_class_count} samples，"
            f"can not do  {N_SPLITS}-fold StratifiedKFold。"
        )

    print("\n" + "=" * 72)
    print(f"Group: {group_name}")
    print(f"File: {data_path}")
    print(f"Target: {actual_target_col}")
    print(f"Samples after cleaning: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print("Class distribution:")
    print(class_counts)
    print("Features:")
    print(X.columns.tolist())

    return X, y


# ============================================================
# 2. RF Pipeline and Group parameter adjustment
# ============================================================
def make_rf_pipeline(rf_params=None):

    params = RF_FIXED_PARAMS.copy()
    if rf_params is not None:
        params.update(rf_params)

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(**params)),
    ])


def _depth_for_sort(value):
    if value is None or pd.isna(value):
        return np.inf
    return float(value)


def select_group_rf_params(
    X,
    y,
    group_name: str,
    tie_tolerance: float = 1e-12,
):
    """
    Use GridSearchCV within the current group to select the final RF parameters.
    Selection rules:
    1. The mean_test_score (ROC-AUC) is the highest;
    2. If there is a complete tie, the one with a shallower max_depth is given priority;
    3. If still tied, the one with fewer n_estimators is chosen first.
    """
    print("\n" + "=" * 72)
    print(f"Selecting RF parameters for {group_name} ...")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    grid_search = GridSearchCV(
        estimator=make_rf_pipeline(),
        param_grid=RF_PARAM_GRID,
        scoring="roc_auc",
        cv=cv,
        n_jobs=N_JOBS,
        refit=False,
        return_train_score=True,
        error_score="raise",
    )
    grid_search.fit(X, y)

    cv_results = pd.DataFrame(grid_search.cv_results_)
    best_mean_auc = float(cv_results["mean_test_score"].max())

    tied = cv_results.loc[
        np.isclose(
            cv_results["mean_test_score"],
            best_mean_auc,
            rtol=0.0,
            atol=tie_tolerance,
        )
    ].copy()

    tied["_depth_sort"] = tied["param_classifier__max_depth"].map(
        _depth_for_sort
    )
    tied["_n_estimators_sort"] = (
        tied["param_classifier__n_estimators"].astype(int)
    )
    tied = tied.sort_values(
        ["_depth_sort", "_n_estimators_sort"],
        ascending=[True, True],
    )

    selected_row = tied.iloc[0]
    selected_pipeline_params = selected_row["params"]

    selected_rf_params = {
        key.replace("classifier__", "", 1): value
        for key, value in selected_pipeline_params.items()
    }

    final_rf_params = RF_FIXED_PARAMS.copy()
    final_rf_params.update(selected_rf_params)

    print(f"{group_name} best mean 5-fold CV AUC: {best_mean_auc:.6f}")
    print(f"Number of tied best combinations: {len(tied)}")
    print(f"{group_name} selected RF parameters:")
    print(final_rf_params)


    cv_output_columns = [
        "params",
        "mean_train_score",
        "std_train_score",
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
    ]
    cv_output = (
        cv_results.loc[:, cv_output_columns]
        .sort_values(
            ["rank_test_score", "mean_test_score"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )

    print(f"\n{group_name} complete GridSearchCV results:")
    with pd.option_context(
        "display.max_colwidth", None,
        "display.max_columns", None,
        "display.width", 200,
    ):
        print(cv_output.to_string(index=False))

    return final_rf_params, best_mean_auc


# ============================================================
# 3. Extract the SHAP value for the positive class (category 1) of binary classification
# ============================================================
def get_binary_class_shap_values(explainer, X_model):

    try:
        shap_values_raw = explainer.shap_values(
            X_model,
            check_additivity=False,
        )
    except TypeError:
        shap_values_raw = explainer.shap_values(X_model)

    if isinstance(shap_values_raw, list):
        if len(shap_values_raw) == 2:
            return np.asarray(shap_values_raw[1])
        if len(shap_values_raw) == 1:
            return np.asarray(shap_values_raw[0])
        raise ValueError(
            f"can not identify SHAP list length：{len(shap_values_raw)}"
        )

    shap_values_raw = np.asarray(shap_values_raw)

    if shap_values_raw.ndim == 2:
        return shap_values_raw

    if shap_values_raw.ndim == 3:

        if shap_values_raw.shape[2] == 2:
            return shap_values_raw[:, :, 1]

        if shap_values_raw.shape[0] == 2:
            return shap_values_raw[1, :, :]

    raise ValueError(
        f"can not identify SHAP output：{shap_values_raw.shape}"
    )


# ============================================================
# 4. Fit the model using the optimal parameters of the current group and plot SHAP
# ============================================================
def fit_and_plot_group_shap(
    X,
    y,
    group_name: str,
    output_prefix: str,
    bar_xlabel: str,
    final_rf_params: dict,
    top_n: int = TOP_N,
):

    rf_pipeline = make_rf_pipeline(final_rf_params)
    rf_pipeline.fit(X, y)

    scaler = rf_pipeline.named_steps["scaler"]
    rf_model = rf_pipeline.named_steps["classifier"]
    X_model = scaler.transform(X)

    print(f"\n{group_name} RF parameters actually used for SHAP:")
    print({
        "n_estimators": rf_model.n_estimators,
        "max_depth": rf_model.max_depth,
        "class_weight": rf_model.class_weight,
        "random_state": rf_model.random_state,
        "n_jobs": rf_model.n_jobs,
    })

    explainer = shap.TreeExplainer(rf_model)
    shap_values = get_binary_class_shap_values(explainer, X_model)

    if shap_values.shape != X.shape:
        raise ValueError(
            f"{group_name} SHAP dimensions do not match the feature matrix："
            f"shap_values.shape={shap_values.shape}, X.shape={X.shape}"
        )

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    total_mean_abs_shap = float(mean_abs_shap.sum())

    if np.isclose(total_mean_abs_shap, 0.0):
        share_of_total = np.zeros_like(mean_abs_shap)
    else:
        share_of_total = mean_abs_shap / total_mean_abs_shap * 100

    shap_df = (
        pd.DataFrame({
            "feature": X.columns,
            "mean_abs_shap": mean_abs_shap,
            "share_of_total_percent": share_of_total,
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    actual_top_n = min(top_n, X.shape[1])
    shap_df_top = shap_df.head(actual_top_n).copy()

    top_features = shap_df_top["feature"].tolist()
    mean_shap_top = shap_df_top["mean_abs_shap"].to_numpy()
    percentage_top = shap_df_top["share_of_total_percent"].to_numpy()

    feature_to_index = {
        feature: index for index, feature in enumerate(X.columns)
    }
    top_indices = [feature_to_index[feature] for feature in top_features]

    X_top_original = X.loc[:, top_features]
    shap_values_top = shap_values[:, top_indices]


    print(f"\n{group_name} complete SHAP importance ranking:")
    with pd.option_context(
        "display.max_rows", None,
        "display.max_colwidth", None,
        "display.width", 160,
    ):
        print(shap_df.to_string(index=False))

    print(f"\n{group_name} Top {actual_top_n} SHAP features used in the figure:")
    print(shap_df_top.to_string(index=False))


    n_features = len(top_features)
    y_pos = np.arange(n_features)[::-1]

    fig = plt.figure(figsize=(16, 8), dpi=500)
    ax_sw = fig.add_axes([0.30, 0.12, 0.65, 0.78])
    ax_bar = ax_sw.twiny()
    ax_txt = fig.add_axes(ax_sw.get_position(), frameon=False)

    ax_bar.set_zorder(0)
    ax_sw.set_zorder(1)
    ax_txt.set_zorder(2)
    ax_sw.patch.set_alpha(0)
    ax_txt.patch.set_alpha(0)

    explanation = shap.Explanation(
        values=shap_values_top,
        data=X_top_original.to_numpy(),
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
    ax_sw.set_xlabel("SHAP value", fontsize=20, color="black")
    ax_sw.set_yticks(y_pos)
    ax_sw.set_yticklabels(top_features, fontsize=20, color="black")
    ax_sw.tick_params(axis="x", labelsize=20, colors="black")
    ax_sw.tick_params(axis="y", labelsize=20, colors="black")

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
    ticks = np.linspace(0, xlim_bar, 5)

    ax_bar.set_xlim(0, xlim_bar)
    ax_bar.set_xticks(ticks)
    ax_bar.set_xticklabels(
        [f"{value:.2f}" for value in ticks],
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
            fontsize=18,
            color="black",
            transform=ax_txt.transData,
        )

    for axis in [ax_sw, ax_bar]:
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(1.5)

    for spine in ax_txt.spines.values():
        spine.set_visible(False)

    figure_path = RESULT_DIR / f"{output_prefix}_SHAP_combined.jpg"
    fig.savefig(
        figure_path,
        dpi=500,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"{group_name} SHAP figure saved to: {figure_path}")

    return {
        "group": group_name,
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_estimators": int(rf_model.n_estimators),
        "max_depth": rf_model.max_depth,
        "class_weight": str(rf_model.class_weight),
        "random_state": int(rf_model.random_state),
    }


# ============================================================
# 5. The complete process of a single group
# ============================================================
def run_group_analysis(
    data_path: Path,
    group_name: str,
    output_prefix: str,
    bar_xlabel: str,
):

    X, y = load_group_data(
        data_path=data_path,
        group_name=group_name,
        target_col=TARGET_COL,
    )

    best_params, best_cv_auc = select_group_rf_params(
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
        final_rf_params=best_params,
        top_n=TOP_N,
    )
    summary["best_mean_5fold_cv_auc"] = best_cv_auc
    return summary


# ============================================================
# 6. main process
# ============================================================
def main():

    msp_summary = run_group_analysis(
        data_path=MSP_DATA,
        group_name="MSP",
        output_prefix="model1_MSP",
        bar_xlabel="MSP Country\nMean (|SHAP| value)",
    )


    non_msp_summary = run_group_analysis(
        data_path=NON_MSP_DATA,
        group_name="Non-MSP",
        output_prefix="model1_nonMSP",
        bar_xlabel="Non-MSP Country\nMean (|SHAP| value)",
    )

    summary_df = pd.DataFrame([msp_summary, non_msp_summary])

    print("\n" + "=" * 72)
    print("All Model 1 RF-SHAP analyses are complete.")
    print("MSP and non-MSP used their own feature sets and were tuned separately.")
    print("Both groups used the same parameter grid, CV design, scoring metric, and random seed.")
    print("Only the two SHAP figures were saved; no CSV or JSON files were generated.")
    print("\nFinal parameter summary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
