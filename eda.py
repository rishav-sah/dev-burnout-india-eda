"""
Developer Burnout EDA — Indian Developer Survey 2026
"""
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

# ── setup ─────────────────────────────────────────────────────────────────────
DATA_RAW  = Path("data/indian_developer_burnout_2026.csv")
DATA_CLEAN = Path("data/indian_developer_burnout_cleaned.csv")
OUT       = Path("outputs")
OUT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
PALETTE = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & INSPECT
# ══════════════════════════════════════════════════════════════════════════════
df_raw = pd.read_csv(DATA_RAW)
print(f"Shape: {df_raw.shape}")
print(f"Duplicate rows: {df_raw.duplicated().sum()}")
print(f"\nMissing values:\n{df_raw.isnull().sum()[df_raw.isnull().sum() > 0]}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA CLEANING
# ══════════════════════════════════════════════════════════════════════════════
df = df_raw.copy()

# --- 2a. Impute numeric columns with median (missing are MCAR at ~2.5%) ------
num_cols_with_na = [
    "upskilling_hours_per_week", "leetcode_problems_solved",
    "certifications_count", "side_projects_count", "github_activity_score",
    "interview_preparation_hours_weekly", "caffeine_intake_per_day",
    "social_media_usage_hours", "emergency_savings_months",
]
for c in num_cols_with_na:
    median = df[c].median()
    df[c] = df[c].fillna(median)
    print(f"  Imputed {c!r} with median={median:.2f}")

# --- 2b. linkedin_job_search_activity: 909 missing (18%) → own category ------
df["linkedin_job_search_activity"] = df["linkedin_job_search_activity"].fillna("Not Active")

# --- 2c. therapy_or_counseling: already has 'No' as explicit category --------
# (no nulls, already clean)

# --- 2d. Ordinal encoding for ordinal categoricals ---------------------------
ordinal_maps = {
    "burnout_risk_category":       {"Low": 0, "Medium": 1, "High": 2},
    "likely_to_switch_job":        {"No": 0, "Maybe": 1, "Yes": 2},
    "mentally_exhausted":          {"No": 0, "Yes": 1},
    "high_layoff_risk":            {"No": 0, "Yes": 1},
    "layoffs_seen_in_company": {
        "No": 0, "Yes - minor (<5%)": 1,
        "Yes - moderate (5-20%)": 2, "Yes - major (>20%)": 3,
    },
    "weekend_work_frequency":  {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3, "Always": 4},
    "night_shift_frequency":   {"Never": 0, "Rarely": 1, "Sometimes": 2, "Often": 3},
    "linkedin_job_search_activity": {"Not Active": 0, "Low": 1, "Medium": 2, "High": 3, "Very High": 4},
    "therapy_or_counseling":   {"No": 0, "Yes - occasionally": 1, "Yes - regularly": 2},
    "promotion_last_2_years":  {"No": 0, "Yes": 1},
}
for col, mapping in ordinal_maps.items():
    df[col + "_enc"] = df[col].map(mapping)

# --- 2e. Drop developer_id (identifier, not analytical) ----------------------
df.drop(columns=["developer_id"], inplace=True)

print(f"\nCleaned shape: {df.shape}")
df.to_csv(DATA_CLEAN, index=False)
print(f"Cleaned data saved → {DATA_CLEAN}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. NUMERIC SUMMARY STATS
# ══════════════════════════════════════════════════════════════════════════════
num_cols = df.select_dtypes(include="number").columns.tolist()
print("\n=== Numeric Summary ===")
summary = df[num_cols].describe().T
summary["skew"] = df[num_cols].skew()
print(summary[["mean","std","min","50%","max","skew"]].round(2).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 4. VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

# ── 4.1 Target distribution ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
targets = [
    ("burnout_risk_category", "Burnout Risk Category"),
    ("mentally_exhausted",    "Mentally Exhausted"),
    ("likely_to_switch_job",  "Likely to Switch Job"),
]
for ax, (col, title) in zip(axes, targets):
    vc = df[col].value_counts()
    colors = [PALETTE.get(k, "#3498db") for k in vc.index]
    bars = ax.bar(vc.index, vc.values, color=colors, edgecolor="white")
    for bar, val in zip(bars, vc.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                f"{val}\n({val/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_ylim(0, vc.max() * 1.2)
plt.suptitle("Target Variable Distributions", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(OUT/"01_target_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 01_target_distributions.png")


# ── 4.2 Key numeric distributions ───────────────────────────────────────────
key_num = [
    "age", "experience_years", "salary_lpa", "weekly_work_hours",
    "sleep_hours", "stress_level", "burnout_score", "anxiety_score",
    "work_life_balance_rating", "imposter_syndrome_score",
    "layoff_anxiety_score", "ai_replacement_fear_score",
]
fig, axes = plt.subplots(3, 4, figsize=(18, 12))
for ax, col in zip(axes.flat, key_num):
    sns.histplot(df[col], ax=ax, kde=True, color="#5dade2", edgecolor="white")
    sk = df[col].skew()
    ax.set_title(f"{col}\nskew={sk:.2f}", fontsize=9, fontweight="bold")
    ax.set_xlabel("")
plt.suptitle("Distributions of Key Numeric Features", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(OUT/"02_numeric_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 02_numeric_distributions.png")


# ── 4.3 Boxplots: key metrics by burnout risk ────────────────────────────────
boxplot_cols = [
    "stress_level", "burnout_score", "anxiety_score",
    "weekly_work_hours", "sleep_hours", "work_life_balance_rating",
    "salary_lpa", "imposter_syndrome_score",
]
order = ["Low", "Medium", "High"]
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for ax, col in zip(axes.flat, boxplot_cols):
    sns.boxplot(data=df, x="burnout_risk_category", y=col,
                order=order, palette=PALETTE, ax=ax, width=0.5)
    ax.set_title(col, fontweight="bold")
    ax.set_xlabel("")
plt.suptitle("Key Metrics by Burnout Risk Category", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(OUT/"03_boxplots_by_burnout.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 03_boxplots_by_burnout.png")


# ── 4.4 Correlation heatmap (numeric) ───────────────────────────────────────
corr_cols = [
    "age", "experience_years", "salary_lpa", "weekly_work_hours", "remote_work_ratio",
    "stress_level", "burnout_score", "anxiety_score", "sleep_hours",
    "work_life_balance_rating", "imposter_syndrome_score",
    "layoff_anxiety_score", "ai_replacement_fear_score", "job_security_confidence",
    "burnout_risk_category_enc", "mentally_exhausted_enc", "likely_to_switch_job_enc",
]
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 7})
ax.set_title("Correlation Heatmap — Key Features", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(OUT/"04_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 04_correlation_heatmap.png")


# ── 4.5 Categorical breakdowns ───────────────────────────────────────────────
cat_cols = ["company_type", "job_role", "employment_type", "education_level",
            "gender", "marital_status"]
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
for ax, col in zip(axes.flat, cat_cols):
    vc = df[col].value_counts()
    sns.barplot(x=vc.values, y=vc.index, ax=ax, palette="Blues_d", orient="h")
    for i, (val, name) in enumerate(zip(vc.values, vc.index)):
        ax.text(val + 5, i, f"{val} ({val/len(df)*100:.1f}%)", va="center", fontsize=8)
    ax.set_title(col, fontweight="bold")
    ax.set_xlabel("Count")
plt.suptitle("Categorical Feature Distributions", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(OUT/"05_categorical_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 05_categorical_distributions.png")


# ── 4.6 Burnout rate by categorical features ─────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(22, 12))
for ax, col in zip(axes.flat, cat_cols):
    burnout_rates = (
        df.groupby(col)["burnout_risk_category"]
        .value_counts(normalize=True)
        .unstack()
        .reindex(columns=["Low", "Medium", "High"])
        .fillna(0)
        .sort_values("High", ascending=True)
    )
    burnout_rates.plot(kind="barh", stacked=True, ax=ax,
                       color=["#2ecc71","#f39c12","#e74c3c"])
    ax.set_title(f"Burnout Risk by {col}", fontweight="bold")
    ax.set_xlabel("Proportion")
    ax.legend(title="Risk", loc="lower right", fontsize=8)
plt.suptitle("Burnout Risk Distribution by Categorical Features", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(OUT/"06_burnout_by_category.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 06_burnout_by_category.png")


# ── 4.7 Outlier detection — salary & weekly hours ───────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sns.boxplot(y=df["salary_lpa"], ax=axes[0], color="#5dade2")
axes[0].set_title("Salary LPA — Outlier Detection", fontweight="bold")
axes[0].set_ylabel("LPA (Lakhs Per Annum)")

sns.boxplot(y=df["weekly_work_hours"], ax=axes[1], color="#f0b27a")
axes[1].set_title("Weekly Work Hours", fontweight="bold")

sns.boxplot(y=df["leetcode_problems_solved"], ax=axes[2], color="#a9cce3")
axes[2].set_title("LeetCode Problems Solved", fontweight="bold")
plt.suptitle("Outlier Detection — Key Numeric Columns", fontweight="bold", fontsize=12)
plt.tight_layout()
plt.savefig(OUT/"07_outlier_detection.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 07_outlier_detection.png")


# ── 4.8 Mental health cluster: stress / burnout / anxiety scatter ─────────────
fig, ax = plt.subplots(figsize=(9, 7))
for cat, grp in df.groupby("burnout_risk_category"):
    ax.scatter(grp["stress_level"], grp["burnout_score"],
               alpha=0.4, s=20, label=cat, color=PALETTE[cat])
ax.set_xlabel("Stress Level (1-10)")
ax.set_ylabel("Burnout Score (1-10)")
ax.set_title("Stress vs Burnout Score by Risk Category", fontweight="bold")
ax.legend(title="Risk")
plt.tight_layout()
plt.savefig(OUT/"08_stress_vs_burnout_scatter.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 08_stress_vs_burnout_scatter.png")


# ── 4.9 Work hours vs sleep hours (work-life balance) ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (x, y, title) in zip(axes, [
    ("weekly_work_hours", "sleep_hours", "Work Hours vs Sleep Hours"),
    ("work_life_balance_rating", "burnout_score", "Work-Life Balance vs Burnout Score"),
]):
    for cat, grp in df.groupby("burnout_risk_category"):
        ax.scatter(grp[x], grp[y], alpha=0.35, s=18, label=cat, color=PALETTE[cat])
    ax.set_xlabel(x); ax.set_ylabel(y)
    ax.set_title(title, fontweight="bold")
    ax.legend(title="Risk")
plt.tight_layout()
plt.savefig(OUT/"09_work_sleep_balance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 09_work_sleep_balance.png")


# ── 4.10 Salary distribution by company type ─────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
order_ct = df.groupby("company_type")["salary_lpa"].median().sort_values(ascending=False).index
sns.boxplot(data=df, x="company_type", y="salary_lpa", order=order_ct,
            palette="Set2", ax=ax)
ax.set_title("Salary Distribution by Company Type", fontweight="bold")
ax.set_xlabel(""); ax.set_ylabel("Salary (LPA)")
plt.tight_layout()
plt.savefig(OUT/"10_salary_by_company_type.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 10_salary_by_company_type.png")


# ── 4.11 Layoff anxiety heatmap by company type × layoffs seen ───────────────
pivot = df.pivot_table(
    values="layoff_anxiety_score",
    index="company_type",
    columns="layoffs_seen_in_company",
    aggfunc="mean"
)
col_order = ["No","Yes - minor (<5%)","Yes - moderate (5-20%)","Yes - major (>20%)"]
pivot = pivot[col_order]
fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, linewidths=0.5)
ax.set_title("Avg Layoff Anxiety Score: Company Type × Layoffs Seen", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"11_layoff_anxiety_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 11_layoff_anxiety_heatmap.png")


# ── 4.12 AI fear vs burnout ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=df, x="burnout_risk_category", y="ai_replacement_fear_score",
            order=order, palette=PALETTE, ax=axes[0])
axes[0].set_title("AI Replacement Fear by Burnout Risk", fontweight="bold")

burnout_by_ai = df.groupby("burnout_risk_category")["ai_replacement_fear_score"].mean()
axes[1].bar(burnout_by_ai.index, burnout_by_ai.values,
            color=[PALETTE[k] for k in burnout_by_ai.index])
axes[1].set_title("Mean AI Fear Score by Burnout Risk", fontweight="bold")
axes[1].set_ylabel("Mean AI Fear Score")
plt.tight_layout()
plt.savefig(OUT/"12_ai_fear_vs_burnout.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 12_ai_fear_vs_burnout.png")


# ── 4.13 Top correlations with burnout_risk_category_enc ─────────────────────
corr_with_burnout = (
    df[num_cols].corr()["burnout_risk_category_enc"]
    .drop("burnout_risk_category_enc")
    .sort_values(key=abs, ascending=False)
    .head(20)
)
fig, ax = plt.subplots(figsize=(10, 7))
colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in corr_with_burnout.values]
ax.barh(corr_with_burnout.index, corr_with_burnout.values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Top 20 Features Correlated with Burnout Risk", fontweight="bold")
ax.set_xlabel("Pearson r")
plt.tight_layout()
plt.savefig(OUT/"13_top_burnout_correlations.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 13_top_burnout_correlations.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5. DEEPER ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

# ── 5.1 Class imbalance analysis ─────────────────────────────────────────────
print("\n=== Class Imbalance ===")
for col in ["burnout_risk_category", "mentally_exhausted", "likely_to_switch_job", "high_layoff_risk"]:
    vc = df[col].value_counts(normalize=True).round(3)
    print(f"{col}:\n{vc.to_string()}\n")

# ── 5.2 Feature means by burnout risk ────────────────────────────────────────
key_metrics = [
    "stress_level", "burnout_score", "anxiety_score", "sleep_hours",
    "weekly_work_hours", "work_life_balance_rating", "imposter_syndrome_score",
    "layoff_anxiety_score", "ai_replacement_fear_score", "job_security_confidence",
    "salary_lpa", "remote_work_ratio",
]
print("\n=== Feature Means by Burnout Risk ===")
print(df.groupby("burnout_risk_category")[key_metrics].mean().round(2).to_string())

# ── 5.3 Multicollinearity check ──────────────────────────────────────────────
high_corr = []
corr_matrix = df[num_cols].corr().abs()
upper = corr_matrix.where(np.triu(np.ones_like(corr_matrix, dtype=bool), k=1))
for col in upper.columns:
    for row in upper.index:
        v = upper.loc[row, col]
        if v >= 0.7 and col != row:
            high_corr.append((row, col, round(v, 3)))
high_corr.sort(key=lambda x: -x[2])
print("\n=== High Correlation Pairs (r ≥ 0.70) ===")
for r, c, v in high_corr:
    print(f"  {r} ↔ {c}: r={v}")

# ── 5.4 Outlier counts (IQR method) ──────────────────────────────────────────
print("\n=== Outlier Counts (IQR method) ===")
outlier_summary = {}
for col in key_metrics + ["salary_lpa", "leetcode_problems_solved"]:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    n_out = ((df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)).sum()
    outlier_summary[col] = n_out
    print(f"  {col}: {n_out} outliers ({n_out/len(df)*100:.1f}%)")

# ── 5.5 Burnout by remote work ratio ──────────────────────────────────────────
df["remote_bucket"] = pd.cut(df["remote_work_ratio"],
                              bins=[0,20,50,80,100], labels=["<20%","20-50%","50-80%",">80%"])
print("\n=== Burnout Rate by Remote Work ===")
print(df.groupby("remote_bucket")["burnout_risk_category"]
        .value_counts(normalize=True).unstack().round(3).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 6. BURNOUT RISK FACTORS PLOT
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 6))
means = df.groupby("burnout_risk_category")[key_metrics].mean()
means_norm = (means - means.min()) / (means.max() - means.min())
x = np.arange(len(key_metrics))
width = 0.25
for i, (cat, color) in enumerate(PALETTE.items()):
    ax.bar(x + i*width, means_norm.loc[cat], width, label=cat, color=color, alpha=0.85)
ax.set_xticks(x + width)
ax.set_xticklabels(key_metrics, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Normalized Mean (0-1)")
ax.set_title("Burnout Risk Factor Profile (Normalized)", fontweight="bold")
ax.legend(title="Risk Level")
plt.tight_layout()
plt.savefig(OUT/"14_burnout_risk_factor_profile.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 14_burnout_risk_factor_profile.png")


# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("EDA COMPLETE — all plots saved to:", OUT)
print("="*70)
