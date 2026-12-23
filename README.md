# AI-Based Student Performance Prediction Using Probability

Estimate a student's probability of passing or failing with categorical Naive Bayes, and see every step of the calculation.

Live app: https://stud-perf.streamlit.app/

## Data

[UCI Student Performance](https://doi.org/10.24432/C5TG7T), Portuguese-language course, CC BY 4.0. 649 records from two Portuguese secondary schools (549 pass, 100 fail).

| Input | Meaning |
|---|---|
| absences | Number of school absences |
| studytime | Weekly band: 1 under 2h, 2 is 2-5h, 3 is 5-10h, 4 over 10h |
| G1 | First-period grade, 0-20 |
| G2 | Second-period grade, 0-20 |

Pass means final grade G3 >= 10. G3 is never an input. The data has no attendance percentage, exact study hours or assignment scores, and none are invented.

## Results (130 held-out students)

| Model | Inputs | Accuracy | Fail recall | ROC-AUC | Brier |
|---|---|---|---|---|---|
| Calibrated Naive Bayes (app) | all four | 90.8% | 75.0% | 0.951 | 0.070 |
| Logistic regression | all four | 90.8% | 65.0% | 0.975 | 0.051 |
| Rule: pass if G2 >= 10 | G2 | 90.8% | 95.0% | n/a | n/a |
| Early warning Naive Bayes | absences, studytime | 84.6% | 0.0% | 0.606 | 0.129 |
| Training pass rate only | none | 84.6% | 0.0% | 0.500 | 0.130 |

What this shows:

- The G2 rule matches the app model on accuracy and finds more failing students.
- Logistic regression gives better probability scores (ROC-AUC and Brier). It finds fewer failing students at threshold 0.50.
- The app uses Naive Bayes because every probability step is visible.
- Without G1 and G2 the models find no failing students at threshold 0.50. This project does not support early warning.

## Run

Use Python 3.12. On Windows run `setup_windows.bat`, then `run_app.bat`.

Manual setup:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Test and check:

```
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/smoke_server.py
```

## Layout

| Path | Purpose |
|---|---|
| streamlit_app.py | Dashboard with six pages |
| train.py | Trains, evaluates and writes reports |
| src/config.py | Features, limits, bins, paths |
| src/data.py | Download, validation, pass label |
| src/modeling.py | Bayes pipeline, breakdown, what-if |
| src/evaluation.py | Split, selection, metrics, baselines |
| src/uncertainty.py | Wilson and bootstrap intervals |
| src/reporting.py | Statistics, figures, report, ZIP export |
| src/charts.py | All dashboard charts |
| src/ui.py | Theme and components |
| models/ | Trained bundle. Never load untrusted joblib files |
| reports/ | Metrics, figures and research report |
| tests/ | Data, math, leakage and UI tests |

## Method

1. Stratified 80/20 split, seed 42 (519 train, 130 test).
2. Four fixed intervals per input. Laplace smoothing: (count + 1) / (class count + 4).
3. Five-fold comparison of raw and sigmoid-calibrated Naive Bayes on training data. Lowest Brier score wins.

Association tests on training data: permutation chi-square with Cramér's V, and Mann-Whitney U with rank-biserial correlation (Bonferroni level 0.0125). G1-G2 dependence is checked within each class.
4. Test set evaluation with Wilson and bootstrap intervals.

## Deploy on Streamlit Community Cloud

Repository `Mirza-9037/stud-perf`, branch `main`, main file `streamlit_app.py`, Python 3.12, no secrets.

## Limitations

The data is small, historical and from two Portuguese schools. It does not prove anything about Pakistani institutions. Absence timing is unknown. G1 and G2 are strongly related, which strains the independence assumption. No fairness audit was done. Use human review.

## More

[Research report](reports/research_report.md), [design notes](DESIGN.md), [UI audit](docs/UI_UX_AUDIT.md). The earlier dropout system stays in the history of the previous repository.
