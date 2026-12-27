"""HR attrition analytics: EDA, statistical tests and classification models.

Dataset: IBM HR Analytics Employee Attrition & Performance — a fictionalised
sample created by IBM data scientists (not real employee records), obtained
from a verified public GitHub mirror. See src/download_data.py.

Run from the repository root:
    python src/download_data.py   # once, fetches data/ (git-ignored)
    python src/train.py           # EDA + tests + models + figures/*.svg

Outputs: figures/*.svg and results.json (all numbers quoted in the README).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_data import DEST, download  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RANDOM_STATE = 42
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.format": "svg",
        "svg.fonttype": "none",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "font.size": 9,
    }
)
COLOURS = {"stay": "#4C72B0", "leave": "#C44E52", "accent": "#DD8452", "grey": "#8C8C8C"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def rate_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Attrition count / n / rate (%) grouped by a categorical column."""
    g = df.groupby(col, observed=True)["AttritionFlag"]
    out = pd.DataFrame({"n": g.size(), "leavers": g.sum()})
    out["rate_pct"] = 100 * out["leavers"] / out["n"]
    return out.reset_index()


def chi2_test(df: pd.DataFrame, col: str) -> dict:
    table = pd.crosstab(df[col], df["AttritionFlag"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * k))) if k > 0 else float("nan")
    return {"chi2": float(chi2), "dof": int(dof), "p_value": float(p),
            "cramers_v": cramers_v}


def mann_whitney(df: pd.DataFrame, col: str) -> dict:
    leavers = df.loc[df["AttritionFlag"] == 1, col].dropna()
    stayers = df.loc[df["AttritionFlag"] == 0, col].dropna()
    u, p = stats.mannwhitneyu(leavers, stayers, alternative="two-sided")
    # Rank-biserial correlation: + means leavers tend to have higher values.
    r_rb = 2 * u / (len(leavers) * len(stayers)) - 1
    return {
        "median_leavers": float(leavers.median()),
        "median_stayers": float(stayers.median()),
        "mean_leavers": float(leavers.mean()),
        "mean_stayers": float(stayers.mean()),
        "u_statistic": float(u),
        "p_value": float(p),
        "rank_biserial_r": float(r_rb),
    }


def annotate_bars(ax, bars, labels):
    for bar, label in zip(bars, labels):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
                label, ha="center", va="bottom", fontsize=8)


def save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure: figures/{name}")


# --------------------------------------------------------------------------- #
# EDA + figures
# --------------------------------------------------------------------------- #
def eda(df: pd.DataFrame) -> dict:
    results: dict = {
        "n_employees": int(len(df)),
        "n_leavers": int(df["AttritionFlag"].sum()),
        "attrition_rate_pct": float(100 * df["AttritionFlag"].mean()),
        "n_columns_raw": int(df.shape[1] - 1),  # minus derived AttritionFlag
        "missing_values_total": int(df.isna().sum().sum()),
    }

    dept = rate_table(df, "Department").sort_values("rate_pct", ascending=False)
    overtime = rate_table(df, "OverTime")
    role = rate_table(df, "JobRole").sort_values("rate_pct", ascending=True)
    satisfaction = rate_table(df, "JobSatisfaction")
    marital = rate_table(df, "MaritalStatus").sort_values("rate_pct", ascending=False)
    travel = rate_table(df, "BusinessTravel").sort_values("rate_pct", ascending=False)

    df = df.copy()
    df["TenureBand"] = pd.cut(
        df["YearsAtCompany"], [-1, 1, 3, 5, 10, 100],
        labels=["0–1", "2–3", "4–5", "6–10", "11+"],
    )
    df["IncomeQuartile"] = pd.qcut(df["MonthlyIncome"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    df["AgeBand"] = pd.cut(df["Age"], [0, 25, 35, 45, 100],
                           labels=["≤25", "26–35", "36–45", "46+"])
    tenure = rate_table(df, "TenureBand")
    income_q = rate_table(df, "IncomeQuartile")
    age_band = rate_table(df, "AgeBand")

    for key, table in [("by_department", dept), ("by_overtime", overtime),
                       ("by_job_role", role), ("by_job_satisfaction", satisfaction),
                       ("by_marital_status", marital), ("by_business_travel", travel),
                       ("by_tenure_band", tenure), ("by_income_quartile", income_q),
                       ("by_age_band", age_band)]:
        results[key] = table.round(2).to_dict("records")

    results["chi_square_tests"] = {
        col: chi2_test(df, col)
        for col in ["OverTime", "Department", "JobSatisfaction", "MaritalStatus",
                    "BusinessTravel", "JobRole", "Gender"]
    }
    results["mann_whitney_tests"] = {
        col: mann_whitney(df, col)
        for col in ["MonthlyIncome", "YearsAtCompany", "Age", "DistanceFromHome",
                    "TotalWorkingYears", "YearsSinceLastPromotion"]
    }
    # Overtime risk ratio
    ot = overtime.set_index("OverTime")["rate_pct"]
    if {"Yes", "No"} <= set(ot.index):
        results["overtime_risk_ratio"] = float(ot["Yes"] / ot["No"])

    # --- Figure 1: department + overtime ---------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    bars = axes[0].bar(dept["Department"], dept["rate_pct"], color=COLOURS["leave"])
    annotate_bars(axes[0], bars, [f"{r:.1f}%\n(n={n})" for r, n in zip(dept["rate_pct"], dept["n"])])
    axes[0].axhline(results["attrition_rate_pct"], ls="--", color=COLOURS["grey"],
                    label=f"Overall {results['attrition_rate_pct']:.1f}%")
    axes[0].set_title("Attrition rate by department")
    axes[0].set_ylabel("Attrition rate (%)"); axes[0].legend(frameon=False)
    axes[0].tick_params(axis="x", rotation=18)
    ot_plot = overtime.set_index("OverTime").loc[["No", "Yes"]].reset_index()
    bars = axes[1].bar(["No overtime", "Overtime"], ot_plot["rate_pct"],
                       color=[COLOURS["stay"], COLOURS["leave"]])
    annotate_bars(axes[1], bars, [f"{r:.1f}%\n(n={n})" for r, n in zip(ot_plot["rate_pct"], ot_plot["n"])])
    axes[1].axhline(results["attrition_rate_pct"], ls="--", color=COLOURS["grey"])
    axes[1].set_title("Attrition rate by overtime")
    axes[1].set_ylabel("Attrition rate (%)")
    for ax in axes:
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.18, 10))
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "attrition_by_department_overtime.svg")

    # --- Figure 2: tenure + income quartile ------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, table, xcol, title in [
        (axes[0], tenure, "TenureBand", "Attrition by years at company"),
        (axes[1], income_q, "IncomeQuartile", "Attrition by monthly-income quartile"),
    ]:
        bars = ax.bar(table[xcol].astype(str), table["rate_pct"], color=COLOURS["accent"])
        annotate_bars(ax, bars, [f"{r:.1f}%" for r in table["rate_pct"]])
        ax.axhline(results["attrition_rate_pct"], ls="--", color=COLOURS["grey"],
                   label=f"Overall {results['attrition_rate_pct']:.1f}%")
        ax.set_title(title); ax.set_ylabel("Attrition rate (%)"); ax.legend(frameon=False)
        ax.set_ylim(0, table["rate_pct"].max() * 1.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=15)
    save(fig, "attrition_by_tenure_income.svg")

    # --- Figure 3: job role + job satisfaction ---------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    bars = axes[0].barh(role["JobRole"], role["rate_pct"], color=COLOURS["stay"])
    for bar, r, n in zip(bars, role["rate_pct"], role["n"]):
        axes[0].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{r:.1f}% (n={n})", va="center", fontsize=8)
    axes[0].axvline(results["attrition_rate_pct"], ls="--", color=COLOURS["grey"])
    axes[0].set_title("Attrition rate by job role")
    axes[0].set_xlabel("Attrition rate (%)")
    axes[0].set_xlim(0, role["rate_pct"].max() * 1.35)
    sat = satisfaction.sort_values("JobSatisfaction")
    bars = axes[1].bar(sat["JobSatisfaction"].astype(str), sat["rate_pct"],
                       color=COLOURS["accent"])
    annotate_bars(axes[1], bars, [f"{r:.1f}%" for r in sat["rate_pct"]])
    axes[1].axhline(results["attrition_rate_pct"], ls="--", color=COLOURS["grey"])
    axes[1].set_title("Attrition by job satisfaction\n(1 = low … 4 = very high)")
    axes[1].set_xlabel("Job satisfaction"); axes[1].set_ylabel("Attrition rate (%)")
    axes[1].set_ylim(0, sat["rate_pct"].max() * 1.3)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "attrition_by_role_satisfaction.svg")
    return results


# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
DROP = ["Attrition", "AttritionFlag", "EmployeeNumber", "EmployeeCount",
        "StandardHours", "Over18"]  # target, ID and constant columns

# Explicit reference (baseline) category for every categorical feature.
# The logistic-regression pipeline's one-hot encoder drops exactly this level,
# so each categorical logistic-regression coefficient / odds ratio compares
# the named category against its reference below (holding the other features
# fixed), instead of being an uninterpretable full-dummy coefficient.
# References are the natural "none" level where one exists (no travel, no
# overtime), otherwise a large, stable group. Numeric features are
# standard-scaled, so their odds ratios are per 1 standard-deviation increase.
# The tree models keep the full one-hot encoding: they have no coefficients to
# interpret against a reference, and dropping a level only removes a split
# they could otherwise use.
REFERENCE_CATEGORIES = {
    "BusinessTravel": "Non-Travel",
    "Department": "Research & Development",
    "EducationField": "Life Sciences",
    "Gender": "Female",
    "JobRole": "Sales Executive",
    "MaritalStatus": "Married",
    "OverTime": "No",
}


def build_models(numeric: list[str], categorical: list[str]) -> dict[str, Pipeline]:
    def preprocessor(drop_reference: bool) -> ColumnTransformer:
        return ColumnTransformer(
            [
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                  ("scaler", StandardScaler())]), numeric),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(
                                      handle_unknown="ignore",
                                      # For logistic regression, drop the
                                      # explicit reference level of each
                                      # categorical feature (see above),
                                      # aligned with `categorical` order.
                                      drop=([REFERENCE_CATEGORIES[c]
                                             for c in categorical]
                                            if drop_reference else None)))]),
                 categorical),
            ]
        )

    return {
        "Logistic regression": Pipeline([
            ("prep", preprocessor(drop_reference=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        "Random forest": Pipeline([
            ("prep", preprocessor(drop_reference=False)),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                           class_weight="balanced_subsample",
                                           random_state=RANDOM_STATE)),
        ]),
        "Gradient boosting": Pipeline([
            ("prep", preprocessor(drop_reference=False)),
            ("clf", GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                               max_depth=3,
                                               random_state=RANDOM_STATE)),
        ]),
    }


def evaluate(name, model, X_train, X_test, y_train, y_test) -> tuple[dict, np.ndarray]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_validate(
        model, X_train, y_train, cv=cv,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "cv_roc_auc_mean": float(cv_scores["test_roc_auc"].mean()),
        "cv_roc_auc_std": float(cv_scores["test_roc_auc"].std()),
        "cv_pr_auc_mean": float(cv_scores["test_pr_auc"].mean()),
        "cv_pr_auc_std": float(cv_scores["test_pr_auc"].std()),
        "test_roc_auc": float(roc_auc_score(y_test, proba)),
        "test_pr_auc": float(average_precision_score(y_test, proba)),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "test_precision": float(precision_score(y_test, pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": [int(v) for v in confusion_matrix(y_test, pred).ravel()],
    }
    print(f"  {name}: CV ROC-AUC {metrics['cv_roc_auc_mean']:.3f}±{metrics['cv_roc_auc_std']:.3f} | "
          f"test ROC-AUC {metrics['test_roc_auc']:.3f} | PR-AUC {metrics['test_pr_auc']:.3f} | "
          f"recall {metrics['test_recall']:.3f} | precision {metrics['test_precision']:.3f}")
    return metrics, proba


def drivers(models: dict, X_test, y_test) -> dict:
    """Logistic-regression odds ratios + random-forest importances."""
    out: dict = {}

    lr = models["Logistic regression"]
    names = lr.named_steps["prep"].get_feature_names_out()
    coefs = lr.named_steps["clf"].coef_[0]
    odds = pd.DataFrame({"feature": names, "coefficient": coefs})
    odds["odds_ratio"] = np.exp(odds["coefficient"])
    odds = odds.reindex(odds["coefficient"].abs().sort_values(ascending=False).index)
    out["logreg_reference_categories"] = dict(REFERENCE_CATEGORIES)
    out["logreg_odds_ratio_interpretation"] = (
        "Each categorical odds ratio compares the named category with the "
        "reference category for that feature in logreg_reference_categories "
        "(the dropped one-hot level), holding the other features fixed. "
        "Numeric features are standard-scaled, so their odds ratios are per "
        "1 standard-deviation increase."
    )
    out["logreg_top_odds_ratios"] = odds.head(12).round(3).to_dict("records")

    rf = models["Random forest"]
    rf_names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.DataFrame({"feature": rf_names,
                        "importance": rf.named_steps["clf"].feature_importances_})
    imp = imp.sort_values("importance", ascending=False)
    out["rf_top_importances"] = imp.head(12).round(4).to_dict("records")

    # Permutation importance on the held-out set (model-agnostic check, RF).
    perm = permutation_importance(rf, X_test, y_test, n_repeats=5,
                                  random_state=RANDOM_STATE, scoring="roc_auc")
    perm_df = pd.DataFrame({"feature": X_test.columns,
                            "roc_auc_drop_mean": perm.importances_mean,
                            "roc_auc_drop_std": perm.importances_std})
    perm_df = perm_df.sort_values("roc_auc_drop_mean", ascending=False)
    out["rf_permutation_importance_top"] = perm_df.head(10).round(4).to_dict("records")

    # --- Figure: drivers --------------------------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    top_or = odds.head(10).iloc[::-1]
    colours = [COLOURS["leave"] if c > 0 else COLOURS["stay"] for c in top_or["coefficient"]]

    def or_label(feature: str) -> str:
        """Label an odds ratio with what it is compared against."""
        if feature.startswith("cat__"):
            variable, _, category = feature[len("cat__"):].partition("_")
            return f"{variable}={category}\n(vs {REFERENCE_CATEGORIES[variable]})"
        return f"{feature[len('num__'):]} (per 1 SD)"

    axes[0].barh([or_label(f) for f in top_or["feature"]],
                 top_or["odds_ratio"], color=colours)
    axes[0].axvline(1, color=COLOURS["grey"], ls="--")
    axes[0].set_xscale("log")
    axes[0].set_title("Logistic regression: odds ratios vs reference category\n"
                      "(top 10 by |coefficient|, log scale)")
    axes[0].set_xlabel("Odds ratio for leaving vs reference (>1 = higher odds)")
    top_imp = imp.head(10).iloc[::-1]
    axes[1].barh(top_imp["feature"].str.replace("num__", "", regex=False)
                 .str.replace("cat__", "", regex=False),
                 top_imp["importance"], color=COLOURS["accent"])
    axes[1].set_title("Random forest: impurity importance (top 10)")
    axes[1].set_xlabel("Importance")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
    save(fig, "feature_drivers.svg")
    return out


def model_figure(probas: dict, y_test) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        axes[0].plot(fpr, tpr, lw=1.8,
                     label=f"{name} (AUC {roc_auc_score(y_test, proba):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, proba)
        axes[1].plot(rec, prec, lw=1.8,
                     label=f"{name} (AP {average_precision_score(y_test, proba):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color=COLOURS["grey"], label="Chance")
    axes[0].set_title("ROC curves (held-out test set)")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[1].axhline(y_test.mean(), ls="--", color=COLOURS["grey"],
                    label=f"Prevalence ({y_test.mean():.3f})")
    axes[1].set_title("Precision–recall curves (held-out test set)")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "model_performance.svg")


# --------------------------------------------------------------------------- #
def main() -> None:
    if not DEST.exists():
        download()
    # utf-8-sig strips the BOM present in the mirrored file.
    df = pd.read_csv(DEST, encoding="utf-8-sig")
    df["AttritionFlag"] = (df["Attrition"] == "Yes").astype(int)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns; "
          f"attrition {df['AttritionFlag'].mean():.1%}")

    results = eda(df)

    feature_df = df.drop(columns=[c for c in DROP if c in df.columns])
    # Bands created inside eda() were on a copy, so feature_df is raw features.
    numeric = feature_df.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in feature_df.columns if c not in numeric]
    X, y = feature_df, df["AttritionFlag"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    results["split"] = {"train_n": int(len(X_train)), "test_n": int(len(X_test)),
                        "test_leavers": int(y_test.sum()),
                        "numeric_features": numeric,
                        "categorical_features": categorical}
    print(f"Train {len(X_train):,} / test {len(X_test):,} "
          f"({int(y_test.sum())} leavers in test)")

    models = build_models(numeric, categorical)
    results["models"] = {}
    probas = {}
    for name, model in models.items():
        metrics, proba = evaluate(name, model, X_train, X_test, y_train, y_test)
        results["models"][name] = metrics
        probas[name] = proba

    # Dummy baseline: predict "stays" for everyone.
    results["dummy_all_stay_accuracy"] = float(1 - y_test.mean())

    model_figure(probas, y_test)
    results["drivers"] = drivers(models, X_test, y_test)

    out_path = ROOT / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
