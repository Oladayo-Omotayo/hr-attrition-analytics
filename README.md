# HR Attrition Analytics — Who Leaves, Why, and What HR Can Do About It

## In plain English

**The problem.** When experienced staff leave, a business pays twice: once to
recruit and train replacements, and again in lost knowledge, disrupted teams
and lower morale. The earlier a company can spot *where* people are most
likely to leave — and *why* — the more chance it has to fix the cause rather
than keep refilling the same roles.

**The data used.** This project analyses 1,470 employee records with 35 fields
covering department, job role, pay, overtime, travel, tenure, satisfaction
scores and whether the employee left. It is the **IBM HR Analytics Employee
Attrition & Performance** dataset: a **fictionalised sample created by IBM
data scientists** for teaching and demonstration. It is not real IBM employee
data, so the findings show how the analysis works and what patterns to look
for — they should not be read as facts about IBM or any real workforce.
237 of the 1,470 employees (16.1%, roughly 1 in 6) are recorded as leavers.

**What I did, step by step:**

1. Downloaded the dataset from a verified public mirror and checked the file
   against a recorded checksum (the data itself is not stored in this repo).
2. Cleaned the data and compared leavers with stayers — by department, role,
   overtime, tenure, pay and satisfaction.
3. Used statistical tests to check which differences are strong enough that
   they are unlikely to be chance.
4. Trained three prediction models to estimate each employee's risk of
   leaving, and tested them on employees the models had never seen.
5. Asked the models which factors matter most, and cross-checked that
   against the simple comparisons in step 2.
6. Turned the findings into practical, measurable actions for an HR team.

![Workflow diagram](figures/workflow.svg)

**What I found.**

- **Overtime is the single clearest warning sign.** 30.5% of employees who
  worked overtime left, compared with 10.4% of those who did not — about
  **2.9 times the rate**.
- **People leave early.** 34.9% of employees in their 0–1 recorded years at the company left,
  falling steadily to 8.1% among those with 11+ years at the company.
  Leavers had a median tenure of 3 years, versus 6 years for stayers.
- **Lower pay goes with higher attrition.** 29.3% of the lowest-paid quarter
  left, versus 10.3% of the highest-paid quarter. The typical (median)
  leaver earned 3,202 a month, compared with 5,204 for the typical stayer
  (amounts as recorded in the dataset).
- **Some roles are much harder to retain.** Sales Representatives left at
  39.8%, Laboratory Technicians at 23.9% and Human Resources staff at 23.1%,
  while Research Directors (2.5%) and Managers (4.9%) rarely left. By
  department, Sales had the highest rate (20.6%), then Human Resources
  (19.0%, but from only 63 people, so treat this one cautiously), then
  Research & Development (13.8%).
- **Satisfaction and travel matter too.** Employees with the lowest job
  satisfaction left at 22.8%, versus 11.3% for the most satisfied. Frequent
  business travellers left at 24.9%, versus 8.0% for non-travellers.
- **The models can flag risk usefully, but not perfectly.** The best model
  (logistic regression) ranked leavers above stayers with a ROC-AUC of 0.80
  on unseen employees. At its default alert threshold it caught 30 of the 47
  leavers in the test group (64%), while also flagging 56 people who stayed —
  so it is a prompt for a supportive conversation, never a verdict on an
  individual.

**What this means for a business decision.** If this pattern appeared in a
real workforce, the highest-value first moves would be to (1) review and
reduce sustained overtime in the teams where it is concentrated, (2) fix the
first-year experience — onboarding, mentoring and early check-ins — since
that is where the losses are heaviest, (3) audit pay for the lowest-paid
quarter and for hard-to-retain roles such as Sales Representatives and
Laboratory Technicians, and (4) use a risk model only to prioritise
*voluntary, supportive* retention conversations, with a human making every
decision. Each action should be piloted in one team and measured against
attrition over the following two quarters before being rolled out.

---

## Results in detail

### Where attrition concentrates

![Attrition by department and overtime](figures/attrition_by_department_overtime.svg)

![Attrition by tenure and income quartile](figures/attrition_by_tenure_income.svg)

![Attrition by job role and job satisfaction](figures/attrition_by_role_satisfaction.svg)

| Segment | Attrition rate |
|---|---:|
| Overall (237 of 1,470) | 16.1% |
| Works overtime / does not | 30.5% / 10.4% |
| 0–1 years at company / 11+ years | 34.9% / 8.1% |
| Lowest income quartile / highest | 29.3% / 10.3% |
| Sales / Human Resources / Research & Development | 20.6% / 19.0% / 13.8% |
| Sales Representative / Laboratory Technician | 39.8% / 23.9% |
| Lowest job satisfaction / highest | 22.8% / 11.3% |
| Travels frequently / does not travel | 24.9% / 8.0% |
| Age 25 or under | 35.8% |

Statistical tests (full values in `results.json`) confirm these gaps are not
plausibly chance: overtime (χ² = 87.6, p ≈ 8×10⁻²¹, Cramér's V = 0.24),
job role (χ² = 86.2, p ≈ 3×10⁻¹⁵, V = 0.24), business travel
(p ≈ 6×10⁻⁶), job satisfaction (p ≈ 0.0006) and department (p ≈ 0.005).
Mann–Whitney tests show leavers have significantly lower monthly income
(medians 3,202 vs 5,204, p ≈ 3×10⁻¹⁴), shorter tenure (3 vs 6 years,
p ≈ 3×10⁻¹³) and are younger (32 vs 36, p ≈ 5×10⁻¹¹). Gender shows **no**
significant association with attrition (p = 0.29). Marital status is
associated in the data (single employees 25.5%), but personal characteristics
like marital status and age must not be used to target individuals — see
Limitations.

### Predicting who is at risk

Three classifiers were compared on a stratified 80/20 split (1,176 train /
294 test, 47 leavers in test), with 5-fold cross-validation on the training
set. Because only 16% leave, accuracy alone is misleading — predicting
"everyone stays" is already 84.0% accurate on the test set while catching
nobody — so ROC-AUC, PR-AUC (average precision) and recall are reported.

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test recall | Test precision | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.828 ± 0.029 | 0.607 ± 0.082 | 0.802 | 0.560 | 0.638 | 0.349 | 0.451 |
| Gradient boosting | 0.814 ± 0.017 | 0.595 ± 0.040 | 0.810 | 0.482 | 0.213 | 0.667 | 0.323 |
| Random forest | 0.804 ± 0.031 | 0.570 ± 0.056 | 0.798 | 0.444 | 0.128 | 0.462 | 0.200 |

Recall/precision/F1 are at the default 0.5 probability threshold. Logistic
regression is the most useful screening model here: it catches 30 of 47 test
leavers (17 missed, 56 false alarms; confusion matrix TN/FP/FN/TP =
191/56/17/30). Gradient boosting ranks risk slightly better on the test set
(ROC-AUC 0.810) but its default threshold is far too conservative for a
retention use case. In practice the threshold should be chosen from the cost
of a missed leaver versus the cost of an unnecessary conversation — a
business decision, not a modelling default.

![Model performance curves](figures/model_performance.svg)

### What drives the predictions

![Feature drivers](figures/feature_drivers.svg)

Permutation importance on the held-out test set (random forest) puts
**OverTime far ahead of everything else**: shuffling it drops ROC-AUC by
0.103, versus 0.020 for JobSatisfaction and 0.017 for StockOptionLevel.
Logistic-regression odds ratios tell a consistent story. Each categorical
odds ratio compares the named category with an explicit **reference
category** for that feature (the one-hot level dropped from the logistic
regression), holding the other features fixed. The reference categories are:
BusinessTravel = Non-Travel, Department = Research & Development,
EducationField = Life Sciences, Gender = Female, JobRole = Sales Executive,
MaritalStatus = Married and OverTime = No. Against those references, the
odds of leaving are higher for overtime workers (OverTime = Yes vs No,
OR 5.08), frequent travellers (Travel_Frequently vs Non-Travel, OR 5.00;
Travel_Rarely vs Non-Travel, OR 2.50), Sales Representatives (vs Sales
Executive, OR 3.32) and Laboratory Technicians (vs Sales Executive,
OR 3.28), and lower for Research Directors (vs Sales Executive, OR 0.23).
Numeric features are standard-scaled, so their odds ratios are per
1 standard-deviation increase: more total working years go with lower odds
(OR 0.54 per standard deviation). Random-forest impurity importance ranks
MonthlyIncome, Age and TotalWorkingYears highest, but that measure is
biased towards continuous variables, so the permutation results are the
more trustworthy guide.

## Recommendations

1. **Tackle sustained overtime first** — cap or rotate it in the teams where
   it concentrates, add headcount where overtime is structural, and track
   overtime hours alongside attrition monthly.
2. **Fix the 0–1 recorded years at the company** — structured onboarding, a named mentor, and
   stay-interviews at 3, 6 and 12 months; early-tenure attrition (34.9%) is
   the largest single pool of losses.
3. **Audit pay where risk is highest** — the lowest income quartile (29.3%
   attrition) and the Sales Representative / Laboratory Technician roles;
   check internal equity and market rates before assuming money is the cause.
4. **Review travel load and satisfaction drivers** for frequent travellers
   and low-satisfaction teams (workload, manager quality, progression).
5. **Use risk scores responsibly** — only to prioritise supportive,
   voluntary conversations; never for performance management or selection;
   exclude personal characteristics (age, gender, marital status) from any
   production model and audit outcomes for bias.
6. **Measure interventions** — pilot each change in one team, compare
   attrition and overtime against a similar team over two quarters, and keep
   only what works.

## Data and attribution

- **Dataset:** IBM HR Analytics Employee Attrition & Performance — a
  fictionalised sample created by IBM data scientists, distributed for
  teaching (e.g. via Kaggle). 1,470 rows, 35 columns, no missing values.
- **Obtained from:** a public GitHub mirror,
  `mragpavank/ibm-hr-analytics-attrition-dataset`
  (`WA_Fn-UseC_-HR-Employee-Attrition.csv`), downloaded by
  `src/download_data.py`. A second independent mirror
  (`mrc03/IBM-HR-Analytics-Employee-Attrition-Performance`) was checked during
  development and returned a byte-identical file (SHA-256
  `a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659`), which
  the download script verifies before writing.
- **Not committed:** the CSV lives in `data/`, which is git-ignored. This
  repo contains code, figures and aggregate results only.

## Approach (technical summary)

- Dropped the ID column (`EmployeeNumber`) and constant columns
  (`EmployeeCount`, `StandardHours`, `Over18`); target is `Attrition`
  (Yes = 1). 23 numeric and 7 categorical features.
- EDA with grouped attrition rates; chi-square tests with Cramér's V for
  categorical factors; Mann–Whitney U tests with rank-biserial effect sizes
  for numeric factors.
- Models: logistic regression (class-weighted), random forest (300 trees,
  class-weighted) and gradient boosting (200 trees), each in a scikit-learn
  pipeline with median/mode imputation, standard scaling for numeric
  features and one-hot encoding for categorical features. Stratified 80/20
  split, seed 42; 5-fold cross-validation on the training set. The logistic
  regression drops one explicit reference category per categorical feature
  (listed under "What drives the predictions" and in `results.json` as
  `drivers.logreg_reference_categories`), so its odds ratios are each
  category versus that reference; the tree models keep the full one-hot
  encoding, as they have no coefficients to interpret against a reference.
- Drivers: logistic-regression odds ratios (categorical: versus the
  reference category above; numeric: per 1 standard-deviation increase),
  random-forest impurity importance, and permutation importance on the
  test set.
- All figures are SVG; every number quoted above is written to
  `results.json` by the training script.

## How to run

```bash
pip install -r requirements.txt
python src/download_data.py   # fetches + checksum-verifies data/ (git-ignored)
python src/train.py           # EDA, tests, models, figures/*.svg, results.json
```

## Repository structure

```
├── README.md
├── requirements.txt
├── results.json          # every number quoted in this README
├── figures/              # SVG figures (workflow + 5 analysis charts)
├── src/
│   ├── download_data.py  # verified data download
│   └── train.py          # EDA, statistical tests, models, figures
└── data/                 # downloaded CSV (git-ignored, not committed)
```

## Limitations

- **Fictional sample data.** Patterns were built into a teaching dataset;
  effect sizes will not transfer to a real workforce. Treat this as a
  methods demonstration.
- **Snapshot, not a timeline.** There are no dates, so the analysis cannot
  show when people leave, seasonal effects, or whether satisfaction dropped
  before leaving. Associations are not proof of causation — overtime, for
  example, may mark understaffed teams rather than directly causing exits.
- **Small subgroups.** Human Resources has only 63 employees; its 19.0% rate
  has wide uncertainty.
- **Missing context.** No manager, team, performance-history, external job
  market or exit-interview data — all likely to matter in reality.
- **Fairness.** The exploratory models include age, gender and marital
  status to describe the sample. A production retention tool should exclude
  protected/personal characteristics, be audited for disparate impact, and
  only ever support voluntary, human-led conversations.
- **Threshold choice.** Reported recall/precision use a 0.5 threshold; the
  right operating point depends on intervention costs and capacity.

## Author

**Oladayo Omotayo** — MSc Data Science, University of Aberdeen.
GitHub: [github.com/Oladayo-Omotayo](https://github.com/Oladayo-Omotayo)
