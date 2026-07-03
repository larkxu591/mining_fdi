"""
This file is used to describe Figure 4d and 4e
(4d) driving mechanism of stage choice in mining FDI for MSP country
(4e) driving mechanism of stage choice in mining FDI for non-MSP country

note:In the previous model comparison, the grid search cv and 10-fold methods did not yield a unique optimal parameter.
Therefore, we retrained and tuned the parameters using the entire dataset,
without using the optimal parameters from the previous step.

"""

import os
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier


# =========================
# global parameter setting
# =========================
config = {
    "font.family": "Arial",
    "font.size": 20,
    "ytick.color": "black",
    "xtick.color": "black"
}
rcParams.update(config)


# =========================
# SHAP beeswarm + mean(|SHAP|) bar
# =========================
def plot_shap_combined_regression(
    data_path,
    save_path,
    bar_xlabel,
    model_params,
    top_n=14,
    target_col="Development Stage"
):
    # =========================
    # 1. read data
    # =========================
    datasets = pd.read_excel(data_path)

    print("\n" + "=" * 70)
    print(f"Reading file: {data_path}")
    print("=" * 70)
    print(datasets.dtypes)
    datasets.info()
    print(datasets.head())
    print("Shape:", datasets.shape)
    print("Length:", len(datasets))

    # =========================
    # 2. define X 和 y
    # =========================
    if target_col in datasets.columns:
        y = datasets[target_col]
        X = datasets.drop(columns=[target_col])
    else:
        y = datasets.iloc[:, 0]
        X = datasets.iloc[:, 1:]
        print(f"[Warning] Column '{target_col}' not found. Use first column as target.")


    y = pd.to_numeric(y, errors='coerce')
    if y.isna().sum() > 0:
        raise ValueError(f"Target column '{target_col}' contains non-numeric values.")

    print("\nTarget unique values:")
    print(sorted(y.unique()))
    print("\nTarget distribution:")
    print(y.value_counts().sort_index())

    # =========================
    # 3. train model
    # =========================
    rf_model = RandomForestRegressor(**model_params)
    rf_model.fit(X, y)
    # =========================
    # 4. SHAP
    # =========================
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X)
    shap_values = np.array(shap_values)

    if shap_values.ndim != 2:
        raise ValueError(f"Unexpected SHAP output shape for regression: {shap_values.shape}")

    feature_names = X.columns
    mean_shap = np.abs(shap_values).mean(axis=0)

    print("\nX.shape:", X.shape)
    print("shap_values.shape:", shap_values.shape)
    print("len(feature_names):", len(feature_names))
    print("len(mean_shap):", len(mean_shap))

    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"SHAP feature dimension mismatch: shap_values.shape={shap_values.shape}, "
            f"len(feature_names)={len(feature_names)}"
        )

    # =========================
    # 5. top14 mean(|SHAP|)
    # =========================
    shap_df = pd.DataFrame({
        "feature": feature_names,
        "mean_shap": mean_shap
    }).sort_values("mean_shap", ascending=False).reset_index(drop=True)

    shap_df_top = shap_df.head(top_n).copy()

    top_features = shap_df_top["feature"].tolist()
    mean_shap_top = shap_df_top["mean_shap"].values

    feature_to_index = {f: i for i, f in enumerate(feature_names)}
    top_index = [feature_to_index[f] for f in top_features]

    X_top = X.loc[:, top_features]
    shap_values_top = shap_values[:, top_index]

    # percentage： top14
    mean_shap_percent = mean_shap_top / mean_shap_top.sum() * 100

    print("\nTop features kept:")
    print(shap_df_top)

    # =========================
    # 6. Create a three-layer coordinate axis
    # =========================
    n_feat = len(top_features)
    y_pos = np.arange(n_feat)[::-1]

    fig = plt.figure(figsize=(16, 9), dpi=500)

    #  beeswarm
    ax_sw = fig.add_axes([0.30, 0.14, 0.65, 0.78])

    #  bar
    ax_bar = ax_sw.twiny()

    # The topmost text axis (transparent)
    ax_txt = fig.add_axes(ax_sw.get_position(), frameon=False)

    # layer order
    ax_bar.set_zorder(0)
    ax_sw.set_zorder(1)
    ax_txt.set_zorder(2)

    ax_sw.patch.set_alpha(0)
    ax_txt.patch.set_alpha(0)

    # =========================
    # 7.  beeswarm： SHAP value
    # =========================
    expl = shap.Explanation(
        values=shap_values_top,
        data=X_top.values,
        feature_names=top_features
    )

    shap.plots.beeswarm(
        expl,
        ax=ax_sw,
        show=False,
        plot_size=None,
        max_display=top_n
    )

    v = np.abs(shap_values_top).max()
    ax_sw.set_xlim(-v, v)
    ax_sw.set_xlabel("SHAP value", fontsize=20, color="black")

    ax_sw.set_yticks(y_pos)
    ax_sw.set_yticklabels(top_features, fontsize=20, color="black")

    ax_sw.tick_params(axis='x', labelsize=20, colors="black")
    ax_sw.tick_params(axis='y', labelsize=20, colors="black")

    # colorbar font
    for ax_ in plt.gcf().axes:
        if ax_ not in [ax_sw, ax_bar, ax_txt]:
            ax_.tick_params(labelsize=20)
            ax_.set_ylabel(ax_.get_ylabel(), fontsize=20)

    # =========================
    # 8. background bar：mean(|SHAP|)
    # =========================
    ax_bar.barh(
        y=y_pos,
        width=mean_shap_top,
        height=0.6,
        color="#f4a3a3",
        alpha=0.45,
        edgecolor="none"
    )

    xlim_bar = mean_shap_top.max() * 1.15
    ax_bar.set_xlim(0, xlim_bar)

    xticks = np.linspace(0, xlim_bar, 5)
    ax_bar.set_xticks(xticks)
    ax_bar.set_xticklabels([f"{x:.3f}" for x in xticks], fontsize=20, color="black")

    ax_bar.set_xlabel(bar_xlabel, fontsize=20, color="black")
    ax_bar.tick_params(axis='x', labelsize=20, colors="black")

    # =========================
    # 9. Percentage of the top-level text
    # =========================
    ax_txt.set_xlim(0, 1)
    ax_txt.set_ylim(ax_sw.get_ylim())
    ax_txt.set_xticks([])
    ax_txt.set_yticks([])

    for spine in ax_txt.spines.values():
        spine.set_visible(False)

    for i, (val, pct) in enumerate(zip(mean_shap_top, mean_shap_percent)):
        ax_txt.text(
            x=0.02,
            y=y_pos[i],
            s=f"{val:.3f} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=16,
            color="black",
            transform=ax_txt.get_yaxis_transform()
        )

    # =========================
    # 10. parameters
    # =========================
    for ax_ in [ax_sw, ax_bar]:
        for spine in ax_.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(1.2)

    # =========================
    # 11. save
    # =========================
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.savefig(save_path, dpi=500, bbox_inches='tight')
    plt.close()

    print(f"\nFigure saved to:\n{save_path}")


# =========================
# 1) MSP
# =========================
plot_shap_combined_regression(
    data_path=r"..\..\Data\use\2.Model\3.Model2_difference_preference\msp_filtered_data.xlsx",
    save_path=r"..\..\Results\Figures\model2_MSP_SHAP_combined.jpg",
    bar_xlabel="MSP Country\nMean (|SHAP| value)",
    model_params={
        "n_estimators": 200,
        "max_depth": None,
        "random_state": 1,
        "n_jobs": -1
    },
    top_n=14,
    target_col="Development Stage"
)


# =========================
# 2) Non-MSP
# =========================
plot_shap_combined_regression(
    data_path=r"..\..\Data\use\2.Model\3.Model2_difference_preference\nonmsp_filtered_data.xlsx",
    save_path=r"..\..\Results\Figures\model2_nonMSP_SHAP_combined.jpg",
    bar_xlabel="Non-MSP Country\nMean (|SHAP| value)",
    model_params={
        "n_estimators": 1000,
        "max_depth": 5,
        "random_state": 1,
        "n_jobs": -1
    },
    top_n=14,
    target_col="Development Stage"
)