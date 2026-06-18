
import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix, roc_curve, precision_recall_curve,
)
from xgboost import XGBClassifier

# ── colour palette ────────────────────────────────────────────────────────────
BLUE   = "#185FA5"
RED    = "#E24B4A"
GREEN  = "#1D9E75"
AMBER  = "#BA7517"
GRAY   = "#888780"
LGRAY  = "#D3D1C7"
BG     = "#F8F7F4"
WHITE  = "#FFFFFF"

sns.set_theme(style="whitegrid", font_scale=0.95)
plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   WHITE,
    "axes.edgecolor":   LGRAY,
    "axes.linewidth":   0.6,
    "grid.color":       LGRAY,
    "grid.linewidth":   0.4,
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right":False,
})


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)
    print(f"  Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"  Churn rate: {df['Churn'].mean()*100:.1f}%")
    return df



def preprocess(df: pd.DataFrame):
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test  = X_test.copy()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols]  = scaler.transform(X_test[num_cols])

    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test, X.columns.tolist()



def train_model(X_train, y_train):
    scale_pw = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=0.7 * scale_pw,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    print("  XGBoost trained successfully")
    return model


def evaluate(model, X_test, y_test, threshold=0.55):
    y_prob = model.predict_proba(X_test)[:, 1]
    for t in np.arange(0.1, 0.9, 0.05):
        y_pred = (y_prob >= t).astype(int)
        print(t, precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred))

    metrics = {
        "AUC-ROC":   round(roc_auc_score(y_test, y_prob), 4),
        "F1 Score":  round(f1_score(y_test, y_pred), 4),
        "Recall":    round(recall_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
    }

    print("\n  ── Evaluation metrics ──────────────────")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")

    return y_prob, y_pred, metrics


def _ax_style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color="#2C2C2A")
    if xlabel: ax.set_xlabel(xlabel, fontsize=9, color=GRAY)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9, color=GRAY)
    ax.tick_params(labelsize=8, colors=GRAY)


def _metric_banner(fig, metrics, dataset_info):
    """Draws a top banner with 5 metric cards."""
    banner_ax = fig.add_axes([0, 0.93, 1, 0.07])
    banner_ax.set_axis_off()

    cards = list(metrics.items())
    colors = [BLUE, GREEN, GREEN, AMBER, GRAY]
    n = len(cards)
    w = 0.17
    gap = (1 - n * w) / (n + 1)

    for i, ((label, val), clr) in enumerate(zip(cards, colors)):
        x = gap + i * (w + gap)
        fancy = FancyBboxPatch((x, 0.05), w, 0.88,
                               boxstyle="round,pad=0.01",
                               facecolor=WHITE, edgecolor=LGRAY, linewidth=0.8,
                               transform=banner_ax.transAxes)
        banner_ax.add_patch(fancy)
        display = f"{val:.1%}" if label in ("Recall","Precision","Accuracy") else f"{val:.3f}"
        banner_ax.text(x + w/2, 0.70, display,
                       transform=banner_ax.transAxes,
                       ha="center", va="center",
                       fontsize=14, fontweight="bold", color=clr)
        banner_ax.text(x + w/2, 0.22, label,
                       transform=banner_ax.transAxes,
                       ha="center", va="center",
                       fontsize=7.5, color=GRAY)

    banner_ax.text(0.99, 0.5,
                   f"XGBoost  |  {dataset_info['train']:,} train  /  {dataset_info['test']:,} test  |  threshold 0.55",
                   transform=banner_ax.transAxes,
                   ha="right", va="center", fontsize=7.5, color=GRAY)



def plot_roc(ax, y_test, y_prob):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"XGBoost (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=LGRAY, lw=1, ls="--", label="Random chance")
    ax.fill_between(fpr, tpr, alpha=0.08, color=BLUE)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, framealpha=0.6)
    _ax_style(ax, "ROC Curve", "False Positive Rate", "True Positive Rate")


def plot_pr(ax, y_test, y_prob):
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    baseline = y_test.mean()
    ax.plot(rec, prec, color=GREEN, lw=2, label="XGBoost")
    ax.axhline(baseline, color=LGRAY, lw=1, ls="--", label=f"Baseline ({baseline:.2f})")
    ax.fill_between(rec, prec, baseline, alpha=0.08, color=GREEN)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, framealpha=0.6)
    _ax_style(ax, "Precision–Recall Curve", "Recall", "Precision")


def plot_confusion(ax, y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    labels_txt = [["True Neg\n(TN)", "False Pos\n(FP)"],
                  ["False Neg\n(FN)", "True Pos\n(TP)"]]
    cmap = sns.light_palette(BLUE, as_cmap=True)
    sns.heatmap(cm, annot=False, fmt="d", cmap=cmap, ax=ax,
                linewidths=1, linecolor=BG, cbar=False)
    for i in range(2):
        for j in range(2):
            clr = WHITE if cm[i, j] > cm.max() * 0.5 else "#2C2C2A"
            ax.text(j + 0.5, i + 0.38, f"{cm[i,j]:,}",
                    ha="center", va="center", fontsize=14,
                    fontweight="bold", color=clr)
            ax.text(j + 0.5, i + 0.65, labels_txt[i][j],
                    ha="center", va="center", fontsize=7.5, color=clr)
    ax.set_xticklabels(["Predicted 0", "Predicted 1"], fontsize=8)
    ax.set_yticklabels(["Actual 0", "Actual 1"], fontsize=8, rotation=0)
    _ax_style(ax, "Confusion Matrix  (threshold = 0.55)")


def plot_feature_importance(ax, model, feature_names, top_n=15):
    fi = pd.Series(model.feature_importances_, index=feature_names)
    top = fi.nlargest(top_n).sort_values()
    short = [f.replace("_No internet service","_No-internet")
              .replace("_No phone service","_No-phone")
              .replace("PaymentMethod_","Pay_")
              .replace("InternetService_","Internet_")
              .replace("Contract_","Contract_") for f in top.index]
    colors = [BLUE if v > 0.1 else ("#3B8BD4" if v > 0.05 else "#B5D4F4")
              for v in top.values]
    bars = ax.barh(short, top.values, color=colors, height=0.65, edgecolor="none")
    for bar, val in zip(bars, top.values):
        ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", ha="left", fontsize=7.5, color=GRAY)
    ax.set_xlim(0, top.values.max() * 1.2)
    _ax_style(ax, f"Top {top_n} Feature Importances", "Importance Score")


def plot_prob_distribution(ax, y_prob, y_test):
    bins = np.linspace(0, 1, 21)
    churn_probs     = y_prob[y_test == 1]
    no_churn_probs  = y_prob[y_test == 0]
    ax.hist(no_churn_probs, bins=bins, alpha=0.65, color=BLUE,
            label="No Churn (actual)", edgecolor="none")
    ax.hist(churn_probs,    bins=bins, alpha=0.65, color=RED,
            label="Churn (actual)",    edgecolor="none")
    ax.axvline(0.55, color=AMBER, lw=1.5, ls="--", label="Threshold (0.55)")
    ax.legend(fontsize=8, framealpha=0.6)
    _ax_style(ax, "Predicted Probability Distribution",
              "Churn Probability", "Count")


def plot_tenure_churn(ax, df_orig, y_test, y_prob):
    tmp = df_orig.iloc[y_test.index].copy()
    tmp["pred_prob"] = y_prob
    tmp["actual"]    = y_test.values
    bins   = [0, 12, 24, 36, 48, 60, 72]
    labels = ["0–12", "12–24", "24–36", "36–48", "48–60", "60–72"]
    tmp["tenure_grp"] = pd.cut(tmp["tenure"], bins=bins, labels=labels)
    rates = tmp.groupby("tenure_grp", observed=True)["actual"].mean() * 100

    colors = [RED if r > 30 else (AMBER if r > 15 else GREEN) for r in rates]
    bars = ax.bar(rates.index, rates.values, color=colors,
                  width=0.6, edgecolor="none")
    for bar, val in zip(bars, rates.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8, color=GRAY)
    ax.set_ylim(0, rates.max() * 1.25)
    _ax_style(ax, "Churn Rate by Tenure (months)", "Tenure Group", "Churn Rate %")


def plot_churn_donut(ax, y_series):
    churn_pct    = y_series.mean() * 100
    no_churn_pct = 100 - churn_pct
    wedges, _ = ax.pie(
        [no_churn_pct, churn_pct],
        colors=[BLUE, RED],
        startangle=90,
        wedgeprops={"width": 0.55, "edgecolor": WHITE, "linewidth": 2},
    )
    ax.text(0, 0.12, f"{churn_pct:.1f}%",
            ha="center", va="center", fontsize=18, fontweight="bold", color=RED)
    ax.text(0, -0.22, "churn rate",
            ha="center", va="center", fontsize=9, color=GRAY)
    ax.legend(wedges, [f"No Churn ({no_churn_pct:.1f}%)", f"Churn ({churn_pct:.1f}%)"],
              loc="lower center", bbox_to_anchor=(0, -0.18),
              fontsize=8, frameon=False, ncol=1)
    ax.set_title("Dataset Split", fontsize=11, fontweight="bold",
                 pad=8, color="#2C2C2A")


def build_dashboard(model, df, y_test, y_prob, y_pred, metrics, feature_names,
                    save_path=None, show=True):
    """
    Builds a single A3-style figure with all 7 charts and a metric banner.
    Set save_path to export a high-res PNG for printing.
    Set show=False to skip the interactive window.
    """
    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    fig.suptitle("Telecom Churn Prediction  —  XGBoost Dashboard",
                 fontsize=16, fontweight="bold", color="#2C2C2A",
                 y=0.975)

    dataset_info = {"train": int(len(df) * 0.8), "test": int(len(df) * 0.2)}
    _metric_banner(fig, metrics, dataset_info)

    gs = gridspec.GridSpec(3, 4, figure=fig,
                           left=0.05, right=0.97,
                           top=0.91, bottom=0.06,
                           wspace=0.38, hspace=0.52)

    ax_roc    = fig.add_subplot(gs[0, 0:2])
    ax_cm     = fig.add_subplot(gs[0, 2:4])
    ax_fi     = fig.add_subplot(gs[1:3, 0:2])
    ax_prob   = fig.add_subplot(gs[1, 2:4])
    ax_tenure = fig.add_subplot(gs[2, 2])
    ax_donut  = fig.add_subplot(gs[2, 3])

    plot_roc(ax_roc, y_test, y_prob)
    plot_confusion(ax_cm, y_test, y_pred)
    plot_feature_importance(ax_fi, model, feature_names)
    plot_prob_distribution(ax_prob, y_prob, y_test)
    plot_tenure_churn(ax_tenure, df, y_test, y_prob)
    plot_churn_donut(ax_donut, df["Churn"])

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight",
                    facecolor=BG, edgecolor="none")
        print(f"\n  Chart saved → {save_path}")

    if show:
        plt.show()

    return fig



def print_charts(model, df, y_test, y_prob, y_pred, metrics, feature_names,
                 output_dir="churn_charts"):
    """
    Exports each chart as a separate high-res PNG (300 dpi) suitable for
    printing on A4 / Letter paper.
    """
    os.makedirs(output_dir, exist_ok=True)

    chart_specs = [
        ("01_roc_curve",            "ROC Curve",
         lambda ax: plot_roc(ax, y_test, y_prob)),
        ("02_precision_recall",     "Precision–Recall Curve",
         lambda ax: plot_pr(ax, y_test, y_prob)),
        ("03_confusion_matrix",     "Confusion Matrix",
         lambda ax: plot_confusion(ax, y_test, y_pred)),
        ("04_feature_importance",   "Top 15 Feature Importances",
         lambda ax: plot_feature_importance(ax, model, feature_names)),
        ("05_prob_distribution",    "Predicted Probability Distribution",
         lambda ax: plot_prob_distribution(ax, y_prob, y_test)),
        ("06_tenure_churn",         "Churn Rate by Tenure",
         lambda ax: plot_tenure_churn(ax, df, y_test, y_prob)),
        ("07_churn_donut",          "Dataset Churn Split",
         lambda ax: plot_churn_donut(ax, df["Churn"])),
    ]

    saved = []
    for fname, title, plot_fn in chart_specs:
        # Feature importance chart needs more height
        h = 9 if "importance" in fname else 6
        fig, ax = plt.subplots(figsize=(9, h), facecolor=BG)
        fig.patch.set_facecolor(BG)

        # Metric subtitle on every individual chart
        metric_str = " | ".join(f"{k}: {v:.3f}" for k, v in metrics.items())
        fig.text(0.5, 0.97, "Telecom Churn — XGBoost",
                 ha="center", fontsize=13, fontweight="bold", color="#2C2C2A")
        fig.text(0.5, 0.935, metric_str,
                 ha="center", fontsize=7.5, color=GRAY)

        plt.subplots_adjust(top=0.88, bottom=0.12, left=0.13, right=0.95)
        plot_fn(ax)

        out = os.path.join(output_dir, f"{fname}.png")
        fig.savefig(out, dpi=300, bbox_inches="tight",
                    facecolor=BG, edgecolor="none")
        plt.close(fig)
        saved.append(out)
        print(f"  Saved: {out}")

    print(f"\n  {len(saved)} charts exported to '{output_dir}/'")
    return saved



def main():
    parser = argparse.ArgumentParser(description="Telecom churn XGBoost pipeline")
    parser.add_argument("--data",        default="data.csv",
                        help="Path to CSV file")
    parser.add_argument("--threshold",   type=float, default=0.55,
                        help="Classification threshold (default 0.55)")
    parser.add_argument("--save-charts", action="store_true",
                        help="Export each chart as a separate PNG for printing")
    parser.add_argument("--save-dashboard", default=None,
                        help="Export full dashboard PNG, e.g. dashboard.png")
    parser.add_argument("--no-show",     action="store_true",
                        help="Do not open the interactive matplotlib window")
    parser.add_argument("--output-dir",  default="churn_charts",
                        help="Directory for individual chart PNGs (default: churn_charts)")
    args = parser.parse_args()

    print("\n── Step 1 / 4 : Loading data ─────────────────")
    df = load_data(args.data)

    print("\n── Step 2 / 4 : Preprocessing ────────────────")
    X_train, X_test, y_train, y_test, feature_names = preprocess(df)

    print("\n── Step 3 / 4 : Training XGBoost ─────────────")
    model = train_model(X_train, y_train)

    print("\n── Step 4 / 4 : Evaluating ───────────────────")
    y_prob, y_pred, metrics = evaluate(model, X_test, y_test, args.threshold)

    show = not args.no_show
    build_dashboard(
        model, df, y_test, y_prob, y_pred, metrics, feature_names,
        save_path=args.save_dashboard,
        show=show,
    )

    if args.save_charts:
        print("\n── Exporting individual charts ───────────────")
        print_charts(
            model, df, y_test, y_prob, y_pred, metrics, feature_names,
            output_dir=args.output_dir,
        )

    print("\nDone.\n")


if __name__ == "__main__":
    main()
