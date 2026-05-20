# Developer Burnout India 2026 — Exploratory Data Analysis

An end-to-end EDA of a 5,000-record survey dataset capturing burnout, mental health, work patterns, and career anxiety among Indian software developers in 2026.

---

## Dataset

| Property | Value |
|---|---|
| Source | `data/indian_developer_burnout_2026.csv` |
| Records | 5,000 developers |
| Features | 50 (28 numeric, 22 categorical) |
| Target | `burnout_risk_category` — Low / Medium / High |
| Secondary targets | `mentally_exhausted`, `likely_to_switch_job`, `high_layoff_risk` |

### Feature Groups

- **Demographics** — age, gender, city, state, marital status, education
- **Career** — job role, company type/size, employment type, experience, salary, switches, promotions
- **Work patterns** — weekly hours, remote ratio, weekend/night work frequency
- **Tech & upskilling** — primary language, tech stack, AI tools usage, LeetCode, certifications, GitHub activity
- **Mental health** — stress, burnout, anxiety, sleep, caffeine, imposter syndrome, therapy
- **Financial security** — emergency savings, layoff anxiety, AI replacement fear, job security confidence
- **Job search activity** — LinkedIn activity, applied jobs, switch intent

---

## Key Findings

### Target Distribution (Class Imbalance)

| Target | Majority Class | Minority Class |
|---|---|---|
| Burnout Risk | Low 59.7% | **High 12.5%** |
| Mentally Exhausted | No 58.9% | Yes 41.1% |
| Likely to Switch | No 68.9% | Yes 8.8% |
| High Layoff Risk | No 97.3% | **Yes 2.7%** |

### Burnout Risk Profile (Low vs High)

| Metric | Low Risk | High Risk | Delta |
|---|---|---|---|
| Stress Level | 3.78 | **6.30** | +2.52 |
| Burnout Score | 3.28 | **7.49** | +4.21 |
| Weekly Work Hours | 43.7h | **62.9h** | +19.2h |
| Sleep Hours | **6.38h** | 5.53h | −0.85h |
| Work-Life Balance | **7.68** | 4.81 | −2.87 |
| Salary LPA | ₹27.3L | ₹26.3L | ≈0 |

> **Salary is not protective.** High-risk and low-risk developers earn virtually the same. Burnout is driven by overwork and poor recovery — not compensation.

### Notable Patterns

- **Fully remote → highest burnout.** Developers with >80% remote work show 16.3% High burnout vs 11.3% for mostly in-office. Likely confounded by freelancers with lower job security.
- **AI replacement fear is a diffuse baseline.** The AI fear score averages **5.19 across all burnout risk groups** — it is a universal low-grade anxiety, not a burnout-specific signal.
- **Salary is heavily right-skewed** (skew=3.98, max ₹308 LPA) — median ₹24 LPA vs mean ₹27 LPA.
- **Sleep is universally low.** Even the Low-risk group averages 6.38h — below clinical recommendations — suggesting a structural problem across the entire population.
- **Strong multicollinearity** between `burnout_score` ↔ `work_life_balance_rating` (r=−0.80) and `stress_level` ↔ `anxiety_score` (r=0.77). Avoid using these pairs as independent features in models.

---

## Data Cleaning

| Issue | Action |
|---|---|
| 10 columns × 125 rows missing (~2.5%) | Median imputation — consistent pattern suggests same respondents skipped a section |
| `linkedin_job_search_activity` — 909 missing (18.2%) | Treated as distinct "Not Active" category — too large to impute |
| No duplicate rows | No action needed |
| `developer_id` — identifier column | Dropped |
| Ordinal categoricals | Encoded: `burnout_risk_category`, `likely_to_switch_job`, `layoffs_seen_in_company`, `weekend_work_frequency`, `night_shift_frequency`, `linkedin_job_search_activity`, `therapy_or_counseling`, `promotion_last_2_years`, `mentally_exhausted`, `high_layoff_risk` |

Cleaned dataset: `data/indian_developer_burnout_cleaned.csv`

---

## Visualizations

All charts are saved in `outputs/`.

| File | Description |
|---|---|
| `01_target_distributions.png` | Burnout risk, mental exhaustion, switch intent — count + % |
| `02_numeric_distributions.png` | Histograms + KDE for 12 key numeric features |
| `03_boxplots_by_burnout.png` | Stress, burnout, sleep, hours, salary, WLB — split by risk |
| `04_correlation_heatmap.png` | Full correlation matrix for numeric features |
| `05_categorical_distributions.png` | Count distributions for company type, role, gender, education |
| `06_burnout_by_category.png` | Stacked burnout risk % by categorical features |
| `07_outlier_detection.png` | Boxplots for salary, weekly hours, LeetCode problems |
| `08_stress_vs_burnout_scatter.png` | Stress vs burnout score — coloured by risk category |
| `09_work_sleep_balance.png` | Work hours vs sleep; WLB rating vs burnout score |
| `10_salary_by_company_type.png` | Salary distribution by company type |
| `11_layoff_anxiety_heatmap.png` | Avg layoff anxiety — company type × layoffs seen |
| `12_ai_fear_vs_burnout.png` | AI replacement fear across burnout risk groups |
| `13_top_burnout_correlations.png` | Top 20 features by correlation with burnout risk |
| `14_burnout_risk_factor_profile.png` | Normalized risk factor profile across all three risk levels |

---

## Recommended Next Steps

### Feature Engineering
- Composite mental health index: `(stress_level + anxiety_score + burnout_score) / 3`
- Binary `overwork_flag`: weekly hours > 60
- `tenure_ratio`: `years_in_current_company / experience_years`

### Transformations Before Modeling
- Log-transform: `salary_lpa`, `leetcode_problems_solved`, `experience_years` (all right-skewed)
- Drop or monitor: `ai_replacement_fear_score` (no variance across target groups)
- One-hot encode: `company_type`, `job_role`, `gender`, `city`

### Modeling
- Handle class imbalance with SMOTE or `class_weight='balanced'`
- Baseline: Logistic Regression, then Random Forest / XGBoost
- Interpret with SHAP values to distinguish work-pattern vs mental-health drivers
- Multicollinear pairs (`burnout_score` / `work_life_balance_rating`, `stress` / `anxiety`) — use PCA or drop one of each pair

### Data Gaps
- Manager relationship quality
- Team size and on-call frequency
- Mental health benefits offered by employer
- Whether overwork is voluntary or mandatory

---

## Project Structure

```
dev-burnout/
├── data/
│   ├── indian_developer_burnout_2026.csv     # raw data
│   └── indian_developer_burnout_cleaned.csv  # cleaned + encoded
├── outputs/
│   └── 01_target_distributions.png           # ... 14 plots total
├── eda.py                                     # full EDA script
└── README.md
```

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Run the EDA:
```bash
python eda.py
```

Outputs are written to `outputs/`. Cleaned data is written to `data/indian_developer_burnout_cleaned.csv`.
