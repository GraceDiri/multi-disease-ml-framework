"""Shared training, evaluation and explainability pipeline used for all three
diseases in this study. Keeping this logic in one place is what makes the
notebook a genuine unified framework rather than three separate scripts that
happen to sit next to each other.
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import shap.explainers._tree as _shap_tree
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from pipeline_parts import MedianModeImputer

sns.set_theme(style="whitegrid")
# A bright, saturated palette used consistently across every chart in this
# project, matching the deployed app's own branding, instead of seaborn's
# default muted/pastel colors.
BRIGHT_BLUE = "#2563EB"
BRIGHT_RED = "#DC2626"
BRIGHT_GREEN = "#16A34A"
BRIGHT_PALETTE = ["#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED", "#0891B2"]
sns.set_palette(BRIGHT_PALETTE)

RESULTS = []  # held-out test set: one row per (disease, model)
CV_RESULTS = []  # repeated cross-validation: one row per (disease, model), mean and SD

# --- compatibility fix -----------------------------------------------------
# XGBoost 3.x stores "base_score" in its raw model dump as a bracketed
# single-element array string (e.g. "[5E-1]") instead of a plain number.
# shap 0.49.1's model loader calls float() on it directly and crashes. This
# patch normalizes that one field right after shap decodes the raw model,
# before its own parsing code touches it. Nothing else is changed.
_original_decode_ubjson = _shap_tree.decode_ubjson_buffer


def _patched_decode_ubjson_buffer(fd):
    jmodel = _original_decode_ubjson(fd)
    try:
        lmp = jmodel["learner"]["learner_model_param"]
        bs = lmp.get("base_score")
        if isinstance(bs, str) and bs.startswith("["):
            lmp["base_score"] = bs.strip("[]")
    except (KeyError, TypeError):
        pass
    return jmodel


_shap_tree.decode_ubjson_buffer = _patched_decode_ubjson_buffer


def class_balance_plot(y, disease_name, figures_dir, positive_label="Positive"):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = pd.Series(y).value_counts().sort_index()
    labels = ["Negative", positive_label] if len(counts) == 2 else counts.index.astype(str)
    ax.bar(labels, counts.values, color=[BRIGHT_BLUE, BRIGHT_RED])
    ax.set_title(f"{disease_name}: Class Balance")
    ax.set_ylabel("Number of patients")
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts.values) * 0.01, str(v), ha="center")
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{disease_name.lower().replace(' ', '_')}_class_balance.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def correlation_heatmap(df, disease_name, figures_dir):
    fig, ax = plt.subplots(figsize=(10, 8))
    numeric = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, ax=ax, annot=False)
    ax.set_title(f"{disease_name}: Feature Correlation Heatmap")
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{disease_name.lower().replace(' ', '_')}_correlation_heatmap.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


MODEL_ORDER = ["Random Forest", "XGBoost", "Stacked Ensemble"]
METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

RF_GRID = {
    "model__max_depth": [None, 4, 8],
    "model__min_samples_leaf": [1, 3, 5],
    "model__max_features": ["sqrt", 0.5],
    "model__class_weight": [None, "balanced"],
}


def _pos_weight(y_train):
    return round(float((y_train == 0).sum()) / float((y_train == 1).sum()), 3)


def _xgb_grid(y_train):
    return {
        "model__max_depth": [2, 3, 4, 6],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__n_estimators": [200, 400],
        "model__subsample": [0.8, 1.0],
        "model__scale_pos_weight": [1.0, _pos_weight(y_train)],
    }


def build_models(y_train, categorical, random_state=42, inner_folds=3, n_iter=12):
    """The three models, each a pipeline that imputes then classifies. Random
    Forest and XGBoost are tuned by a randomized search over the grids above,
    scored by F1 on inner folds of the training data only. The stacked
    ensemble keeps fixed base settings with class weighting."""
    inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=random_state)
    rf = RandomizedSearchCV(
        Pipeline([("impute", MedianModeImputer(categorical)),
                  ("model", RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1))]),
        RF_GRID, n_iter=n_iter, scoring="f1", cv=inner, random_state=random_state, n_jobs=1,
    )
    xgb = RandomizedSearchCV(
        Pipeline([("impute", MedianModeImputer(categorical)),
                  ("model", XGBClassifier(n_estimators=300, eval_metric="logloss",
                                          random_state=random_state, n_jobs=4))]),
        _xgb_grid(y_train), n_iter=n_iter, scoring="f1", cv=inner, random_state=random_state, n_jobs=1,
    )
    stack = Pipeline([
        ("impute", MedianModeImputer(categorical)),
        ("model", StackingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                              random_state=random_state)),
                ("xgb", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                      scale_pos_weight=_pos_weight(y_train), eval_metric="logloss",
                                      random_state=random_state, n_jobs=1)),
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5, n_jobs=1,
        )),
    ])
    return {"Random Forest": rf, "XGBoost": xgb, "Stacked Ensemble": stack}


def _scores(y_true, pred, proba):
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
    }


def nested_cv(X, y, categorical, disease_name, n_splits=5, n_repeats=5, random_state=42):
    """Repeated stratified 5-fold cross-validation (5 x 5 = 25 folds). Imputation
    and tuning are refit inside every training fold, so each score comes from
    patients the whole pipeline never saw. Returns the per-fold scores."""
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    rows = []
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        for name, model in build_models(y_tr, categorical, random_state=random_state).items():
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]
            rows.append({"Disease": disease_name, "Model": name, "Fold": fold,
                         **_scores(y_te, (proba >= 0.5).astype(int), proba)})
    folds = pd.DataFrame(rows)
    for name in MODEL_ORDER:
        sub = folds[folds["Model"] == name]
        row = {"Disease": disease_name, "Model": name}
        for m in METRICS:
            row[f"{m} mean"] = round(sub[m].mean(), 3)
            row[f"{m} SD"] = round(sub[m].std(), 3)
        CV_RESULTS.append(row)
        print(f"{disease_name} / {name}: " + "  ".join(
            f"{m}={row[m + ' mean']:.3f}+/-{row[m + ' SD']:.3f}" for m in METRICS))
    return folds


def pick_best(folds):
    """Best model = highest mean cross-validated F1. Ties (to 3 decimals) go to
    the higher mean ROC-AUC, then to the simpler model in MODEL_ORDER."""
    summary = folds.groupby("Model")[["F1", "ROC-AUC"]].mean().round(3)
    summary["order"] = [MODEL_ORDER.index(m) for m in summary.index]
    summary = summary.sort_values(["F1", "ROC-AUC", "order"], ascending=[False, False, True])
    return summary.index[0]


def train_models(X_train, y_train, categorical, random_state=42):
    models = build_models(y_train, categorical, random_state=random_state, inner_folds=5)
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        if hasattr(model, "best_estimator_"):
            print(f"{name} chosen settings:", model.best_params_)
            fitted[name] = model.best_estimator_
        else:
            fitted[name] = model
    return fitted


def evaluate_models(models, X_test, y_test, disease_name, figures_dir, best_name):
    for name, model in models.items():
        proba = model.predict_proba(X_test)[:, 1]
        s = _scores(y_test, (proba >= 0.5).astype(int), proba)
        RESULTS.append({"Disease": disease_name, "Model": name, **{k: round(v, 3) for k, v in s.items()}})
        print(f"{disease_name} / {name} (held-out test): " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))

    best_model = models[best_name]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test, ax=axes[0], cmap="Blues")
    axes[0].set_title(f"{disease_name}: Confusion Matrix ({best_name})")
    RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=axes[1], name=best_name)
    axes[1].set_title(f"{disease_name}: ROC Curve ({best_name})")
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{disease_name.lower().replace(' ', '_')}_confusion_roc.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)
    return best_model


def _shap_values(pipe, X_train, X_test):
    """SHAP values for the classifier step, computed on imputed values (the
    imputer was fitted on training rows only)."""
    imputer, model = pipe.named_steps["impute"], pipe.named_steps["model"]
    Xt = imputer.transform(X_test)
    if isinstance(model, (RandomForestClassifier, XGBClassifier)):
        sv = shap.TreeExplainer(model).shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, 1]
    else:
        explainer = shap.Explainer(model.predict_proba, imputer.transform(X_train), algorithm="permutation")
        sv = explainer(Xt).values[:, :, 1]
    return sv, Xt


def run_shap(model, X_train, X_test, disease_name, figures_dir):
    shap_values, Xt = _shap_values(model, X_train, X_test)
    shap.summary_plot(shap_values, Xt, show=False, max_display=12, plot_size=(11, 5))
    fig = plt.gcf()
    plt.title(f"{disease_name}: SHAP Feature Importance")
    plt.tight_layout()
    out = os.path.join(figures_dir, f"{disease_name.lower().replace(' ', '_')}_shap_summary.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)

    mean_abs = np.abs(shap_values).mean(axis=0)
    return pd.Series(mean_abs, index=Xt.columns).sort_values(ascending=False)


def _slug(disease_name):
    return disease_name.lower().replace(" ", "_")


def dataset_preview_image(df, disease_name, figures_dir, stage, n=8, max_cols=14):
    shown = df.iloc[:n, :max_cols].copy()
    for c in shown.columns:
        if shown[c].dtype == float:
            shown[c] = shown[c].round(2)
    fig, ax = plt.subplots(figsize=(min(1.1 * len(shown.columns), 18), 0.5 * (n + 2)))
    ax.axis("off")
    note = "" if df.shape[1] <= max_cols else f"  (showing first {max_cols} of {df.shape[1]} columns)"
    ax.set_title(f"{disease_name}: Sample of the {stage} dataset{note}", fontsize=11, pad=14)
    tbl = ax.table(cellText=shown.values, colLabels=shown.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{_slug(disease_name)}_dataset_preview_{stage}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def summary_statistics_image(df, disease_name, figures_dir):
    desc = df.describe().round(2).reset_index().rename(columns={"index": "statistic"})
    max_cols = 10
    shown = desc.iloc[:, :max_cols]
    fig, ax = plt.subplots(figsize=(min(1.3 * len(shown.columns), 16), 0.45 * (len(shown) + 2)))
    ax.axis("off")
    note = "" if desc.shape[1] <= max_cols else f"  (showing first {max_cols - 1} of {desc.shape[1] - 1} features)"
    ax.set_title(f"{disease_name}: Summary Statistics{note}", fontsize=11, pad=14)
    tbl = ax.table(cellText=shown.values, colLabels=shown.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{_slug(disease_name)}_summary_statistics.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def missing_values_plot(df, disease_name, figures_dir):
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(max(9, 0.45 * len(nulls) + 2), 4.2))
    if len(nulls) == 0:
        ax.text(0.5, 0.5, "No missing values in this raw dataset", ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        ax.bar(nulls.index, nulls.values, color=BRIGHT_RED)
        ax.set_ylabel("Number of missing values")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        for i, v in enumerate(nulls.values):
            ax.text(i, v + max(nulls.values) * 0.01, str(v), ha="center", va="bottom")
    ax.set_title(f"{disease_name}: Missing Values by Feature (raw data)")
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{_slug(disease_name)}_missing_values.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def feature_distributions_plot(df, disease_name, figures_dir, exclude=("target",)):
    numeric = df.select_dtypes(include=[np.number]).drop(columns=[c for c in exclude if c in df.columns])
    n = len(numeric.columns)
    n_cols = 4
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numeric.columns):
        axes[i].hist(numeric[col].dropna(), bins=20, color=BRIGHT_BLUE, edgecolor="white")
        axes[i].set_title(col, fontsize=10)
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{disease_name}: Feature Distributions", fontsize=13)
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{_slug(disease_name)}_feature_distributions.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def boxplots_by_class(df, target_col, disease_name, figures_dir, top_features, positive_label="Positive"):
    n = len(top_features)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, top_features):
        data = [df.loc[df[target_col] == 0, col].dropna(), df.loc[df[target_col] == 1, col].dropna()]
        bp = ax.boxplot(data, tick_labels=["Negative", positive_label], patch_artist=True,
                         medianprops=dict(color="white", linewidth=2))
        for patch, color in zip(bp["boxes"], [BRIGHT_BLUE, BRIGHT_RED]):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        ax.set_title(col, fontsize=10)
    fig.suptitle(f"{disease_name}: Top Features by Outcome Class", fontsize=13)
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{_slug(disease_name)}_boxplots_by_class.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def all_metrics_bar_chart(disease_name, figures_dir):
    df = pd.DataFrame([r for r in RESULTS if r["Disease"] == disease_name])
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(9, 5))
    df.set_index("Model")[metrics].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"{disease_name}: All Metrics by Model")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{_slug(disease_name)}_all_metrics_comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def builtin_feature_importance_plot(model, feature_names, disease_name, figures_dir, model_name):
    if isinstance(model, Pipeline):
        model = model.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        print(f"skipped built-in importance plot for {disease_name} ({model_name} has no feature_importances_)")
        return
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(importances.index[::-1], importances.values[::-1], color=BRIGHT_GREEN)
    ax.set_xlabel("Importance")
    ax.set_title(f"{disease_name}: {model_name} Built-in Feature Importance")
    fig.tight_layout()
    out = os.path.join(figures_dir, f"{_slug(disease_name)}_builtin_feature_importance.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def shap_dependence_plot(model, X_train, X_test, top_feature, disease_name, figures_dir):
    shap_values, Xt = _shap_values(model, X_train, X_test)
    fig = plt.figure(figsize=(7, 5))
    shap.dependence_plot(top_feature, shap_values, Xt, show=False, ax=plt.gca())
    plt.title(f"{disease_name}: SHAP Dependence on {top_feature}")
    plt.tight_layout()
    out = os.path.join(figures_dir, f"{_slug(disease_name)}_shap_dependence_{top_feature}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def workflow_diagram(figures_dir):
    steps = [
        "1. Three Public\nClinical Datasets",
        "2. Encoding and\nMissing-Value Flags",
        "3. Repeated 5-Fold CV\n+ 80/20 Test Split",
        "4. Impute, Tune, Train\n(training data only)",
        "5. Evaluate on\nFive Metrics",
        "6. SHAP\nExplainability",
        "7. Interactive\nStreamlit Tool",
    ]
    import matplotlib.lines as mlines
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyBboxPatch

    # A single consistent accent color throughout, in the plain bordered-box
    # style used in published methodology figures, not a rainbow gradient.
    fill_color = "#1D4ED8"
    edge_color = "#1E3A8A"
    line_color = "#1E293B"

    n = len(steps)
    n_cols = 3
    n_rows = int(np.ceil(n / n_cols))
    box_w, box_h = 2.5, 1.0
    hgap, vgap = 0.9, 0.9

    def pos(i):
        row = i // n_cols
        col = i % n_cols
        x = col * (box_w + hgap)
        y = (n_rows - 1 - row) * (box_h + vgap)  # row 0 (steps 1-3) at the top
        return x, y

    fig, ax = plt.subplots(figsize=(9.0, 2.3 * n_rows))
    ax.axis("off")
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    for i, step in enumerate(steps):
        x, y = pos(i)
        box = FancyBboxPatch(
            (x, y), box_w, box_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.5, edgecolor=edge_color, facecolor=fill_color, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x + box_w / 2, y + box_h / 2, step, ha="center", va="center",
                color="white", fontsize=10.5, fontweight="bold", linespacing=1.45, zorder=3)

        is_last_in_row = (i % n_cols == n_cols - 1) or (i == n - 1)
        if not is_last_in_row and i < n - 1:
            # plain straight arrow to the next box in the same row
            nx, ny = pos(i + 1)
            arrow = mpatches.FancyArrowPatch(
                (x + box_w + 0.06, y + box_h / 2), (nx - 0.06, ny + box_h / 2),
                arrowstyle="-|>", mutation_scale=16, linewidth=1.8, color=line_color, zorder=1,
            )
            ax.add_patch(arrow)
        elif i < n - 1:
            # orthogonal elbow connector from the end of this row down to the
            # start of the next row: straight segments only, one arrowhead.
            nx, ny = pos(i + 1)
            start = (x + box_w / 2, y)
            end = (nx + box_w / 2, ny + box_h + 0.06)
            mid_y = y - vgap / 2
            ax.add_line(mlines.Line2D([start[0], start[0]], [start[1], mid_y],
                                       color=line_color, linewidth=1.8, zorder=1))
            ax.add_line(mlines.Line2D([start[0], end[0]], [mid_y, mid_y],
                                       color=line_color, linewidth=1.8, zorder=1))
            arrow = mpatches.FancyArrowPatch(
                (end[0], mid_y), (end[0], end[1]),
                arrowstyle="-|>", mutation_scale=16, linewidth=1.8, color=line_color, zorder=1,
            )
            ax.add_patch(arrow)

    total_w = n_cols * (box_w + hgap) - hgap
    total_h = n_rows * (box_h + vgap) - vgap
    ax.set_xlim(-0.3, total_w + 0.3)
    ax.set_ylim(-0.3, total_h + 0.4)
    ax.set_aspect("equal")
    ax.set_title("Unified Framework: End-to-End Methodology", fontsize=14,
                 fontweight="bold", color="#0F172A", pad=10)
    fig.tight_layout()
    out = os.path.join(figures_dir, "workflow_diagram.png")
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out)


def save_model(model, disease_name, models_dir):
    out = os.path.join(models_dir, f"{disease_name.lower().replace(' ', '_')}_model.joblib")
    joblib.dump(model, out)
    print("saved", out)
    return out
