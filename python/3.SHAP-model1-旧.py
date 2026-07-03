"""
This file is used to describe Figure 3b and 3c
(3b) driving mechanism of outward FDI for MSP country
(3c) driving mechanism of outward FDI for non-MSP country

note:In the previous model comparison, the grid search cv and 10-fold methods did not yield a unique optimal parameter.
Therefore, we retrained and tuned the parameters using the entire dataset,
without using the optimal parameters from the previous step.

"""

import matplotlib
matplotlib.use('Agg')

import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.ensemble import RandomForestClassifier


# =========================
# local plotting parameters
# =========================
config = {
    "font.family": "Arial",
    "font.size": 20,
    "ytick.color": "black",
    "xtick.color": "black"
}
rcParams.update(config)


# =========================
# Tool Function 1: Extract SHAP values for the positive class in binary classification
# =========================

def get_binary_class_shap_values(explainer, X):
    shap_values_raw = explainer.shap_values(X)

    # 情况1：老版本常见，返回 list，二分类时通常长度为2
    if isinstance(shap_values_raw, list):
        if len(shap_values_raw) == 2:
            return np.array(shap_values_raw[1])  # 取正类
        elif len(shap_values_raw) == 1:
            return np.array(shap_values_raw[0])
        else:
            raise ValueError(f"Unexpected list length for SHAP values: {len(shap_values_raw)}")


    shap_values_raw = np.array(shap_values_raw)

    if shap_values_raw.ndim == 2:
        # shape = (n_samples, n_features)
        return shap_values_raw

    elif shap_values_raw.ndim == 3:

        # (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
        if shap_values_raw.shape[2] == 2:
            # (n_samples, n_features, n_classes)
            return shap_values_raw[:, :, 1]
        elif shap_values_raw.shape[0] == 2:
            # (n_classes, n_samples, n_features)
            return shap_values_raw[1, :, :]
        else:
            raise ValueError(f"Unexpected 3D SHAP shape: {shap_values_raw.shape}")

    else:
        raise ValueError(f"Unexpected SHAP output shape: {shap_values_raw.shape}")


# =========================
# plot: SHAP beeswarm + mean(|SHAP|) bar

# =========================
def plot_shap_combined(
    data_path,
    save_path,
    bar_xlabel,
    model_params,
    top_n=12,
    target_col="country_is_FDI"
):
    # ========= 1. 读取数据 =========
    datasets = pd.read_excel(data_path)

    print("\n" + "=" * 60)
    print(f"Reading file: {data_path}")
    print("=" * 60)
    print(datasets.dtypes)
    datasets.info()
    print(datasets.head())
    print("Shape:", datasets.shape)

    if target_col in datasets.columns:
        y = datasets[target_col]
        X = datasets.drop(columns=[target_col])
    else:

        y = datasets.iloc[:, 0]
        X = datasets.iloc[:, 1:]
        print(f"[Warning] Column '{target_col}' not found. Use the first column as target instead.")

    # ========= 2. print data =========
    print("\nNumber of unique classes:")
    print(y.nunique())
    print("\nClass distribution:")
    print(y.value_counts())

    # ========= 3. model =========
    rf_model = RandomForestClassifier(**model_params)
    rf_model.fit(X, y)

    # ========= 4. SHAP =========
    explainer = shap.TreeExplainer(rf_model)
    shap_values = get_binary_class_shap_values(explainer, X)

    # check
    print("\nX.shape:", X.shape)
    print("shap_values.shape:", shap_values.shape)
    print("len(feature_names):", len(X.columns))

    if shap_values.shape[1] != X.shape[1]:
        raise ValueError(
            f"SHAP feature dimension mismatch: shap_values.shape={shap_values.shape}, X.shape={X.shape}"
        )

    # ========= 5. calculate mean(|SHAP|)  =========
    feature_names = X.columns
    mean_shap = np.abs(shap_values).mean(axis=0)

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "mean_shap": mean_shap
    }).sort_values("mean_shap", ascending=False).reset_index(drop=True)

    # top_n
    shap_df_top = shap_df.head(top_n).copy()

    top_features = shap_df_top["feature"].tolist()
    mean_shap_top = shap_df_top["mean_shap"].values

    feature_to_index = {f: i for i, f in enumerate(feature_names)}
    top_indices = [feature_to_index[f] for f in top_features]

    X_top = X.loc[:, top_features]
    shap_values_top = shap_values[:, top_indices]

    mean_shap_percent = mean_shap_top / mean_shap_top.sum() * 100

    print("\nTop features kept:")
    print(shap_df_top)

    # ========= 6. plot =========
    n_feat = len(top_features)
    y_pos = np.arange(n_feat)[::-1]

    fig = plt.figure(figsize=(16, 8), dpi=500)

    #  beeswarm
    ax_sw = fig.add_axes([0.30, 0.12, 0.65, 0.78])

    #  bar
    ax_bar = ax_sw.twiny()

    # text
    ax_txt = fig.add_axes(ax_sw.get_position(), frameon=False)
    ax_txt.set_xlim(0, 1)
    ax_txt.set_ylim(ax_sw.get_ylim())
    ax_txt.set_xticks([])
    ax_txt.set_yticks([])
    ax_txt.patch.set_alpha(0)

    # Layer order：bar < beeswarm < text
    ax_bar.set_zorder(0)
    ax_sw.set_zorder(1)
    ax_txt.set_zorder(2)

    ax_sw.patch.set_alpha(0)
    ax_txt.patch.set_alpha(0)

    #  explanation
    expl = shap.Explanation(
        values=shap_values_top,
        data=X_top.values,
        feature_names=top_features
    )

    # beeswarm
    shap.plots.beeswarm(
        expl,
        ax=ax_sw,
        show=False,
        plot_size=None,
        max_display=top_n
    )

    # SHAP x axis
    # SHAP x axis: enlarge the left side to reserve blank space for labels
    v = np.abs(shap_values_top).max()

    left_pad_ratio = 0.08
    left_pad = max(v * left_pad_ratio, 0.015)

    ax_sw.set_xlim(-v - left_pad, v)
    ax_sw.set_xlabel("SHAP value", fontsize=20, color="black")

    # y axis label
    ax_sw.set_yticks(y_pos)
    ax_sw.set_yticklabels(top_features, fontsize=20, color="black")

    # font
    ax_sw.tick_params(axis='x', labelsize=20, colors="black")
    ax_sw.tick_params(axis='y', labelsize=20, colors="black")

    # colorbar font
    for ax in fig.axes:
        if ax not in [ax_sw, ax_bar, ax_txt]:
            ax.tick_params(labelsize=20, colors="black")
            ax.set_ylabel(ax.get_ylabel(), fontsize=20, color="black")

    # bar
    ax_bar.barh(
        y=y_pos,
        width=mean_shap_top,
        height=0.6,
        color="#f4a3a3",
        alpha=0.45,
        edgecolor="none"
    )

    # bar x asix range
    xlim_bar = mean_shap_top.max() * 1.15
    ax_bar.set_xlim(0, xlim_bar)
    ticks = np.linspace(0, xlim_bar, 5)
    ax_bar.set_xticks(ticks)
    ax_bar.set_xticklabels([f"{x:.2f}" for x in ticks], fontsize=20, color="black")
    ax_bar.set_xlabel(bar_xlabel, fontsize=20, color="black")
    ax_bar.tick_params(axis='x', labelsize=20, colors="black")

    ax_txt.set_ylim(ax_sw.get_ylim())

    # Make text axis follow the enlarged SHAP x-axis
    ax_txt.set_xlim(ax_sw.get_xlim())
    ax_txt.set_ylim(ax_sw.get_ylim())

    # Put labels in the newly added blank region on the left
    label_x = -v - left_pad * 0.9

    for i, (val, pct) in enumerate(zip(mean_shap_top, mean_shap_percent)):
        ax_txt.text(
            x=label_x,
            y=y_pos[i],
            s=f"{val:.3f} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=18,
            color="black",
            transform=ax_txt.transData
        )

    for ax in [ax_sw, ax_bar]:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(1.5)


    for spine in ax_txt.spines.values():
        spine.set_visible(False)

    # ========= 7. save =========
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.savefig(
        save_path,
        dpi=500,
        bbox_inches='tight'
    )
    plt.close()

    print(f"\nFigure saved to:\n{save_path}")


# =========================
# 1) MSP
# =========================
plot_shap_combined(
    data_path=r"..\..\Data\use\2.Model\2.Model1_FDI_motivation\msp_filtered_data.xlsx",
    save_path=r"..\..\Results\Figures\model1_MSP_SHAP_combined.jpg",
    bar_xlabel="MSP Country\nMean (|SHAP| value)",
    model_params={
        "n_estimators": 1000,
        "max_depth": 5,
        "random_state": 1,
        "n_jobs": -1
    },
    top_n=12,
    target_col="country_is_FDI"
)


# =========================
# 2) Non-MSP
# =========================
plot_shap_combined(
    data_path=r"..\..\Data\use\2.Model\2.Model1_FDI_motivation\nonmsp_filtered_data.xlsx",
    save_path=r"..\..\Results\Figures\model1_nonMSP_SHAP_combined.jpg",
    bar_xlabel="Non-MSP Country\nMean (|SHAP| value)",
    model_params={
        "n_estimators": 1000,
        "max_depth": 5,
        "random_state": 1,
        "n_jobs": -1
    },
    top_n=12,
    target_col="country_is_FDI"
)