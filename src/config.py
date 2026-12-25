"""Dataset contract and paths for the pass/fail probability project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "student-por.csv"
MODEL_PATH = ROOT / "models" / "model_bundle.joblib"
REPORTS = ROOT / "reports"
SEED = 42
DATA_URL = "https://archive.ics.uci.edu/static/public/320/student%2Bperformance.zip"
REPO_URL = "https://github.com/Mirza-9037/stud-perf"
TITLE = "AI-Based Student Performance Prediction Using Probability"
PAPER_AUTHORS = [
    "Mirza Obaidullah",
    "Maham Nadeem",
    "Shifa Irfan",
    "Laiba Khan",
    "Memoona Khan Simair",
    "Natasha Waseem",
    "Areesha Khalid Qureshi",
]
PAPER_AFFILIATION = "UIT University, Karachi, Pakistan"
PAPER_RQS = [
    ("RQ1", "Factor associations", "How observed factors relate to passing (training-set tests & Table 3).", "Explore the data"),
    ("RQ2", "Calibration benefit", "Whether sigmoid calibration improves probability quality on CV folds (Table 4).", "Check model quality"),
    ("RQ3", "Input sensitivity", "How predicted probability responds when a single input changes (what-if).", "Predict"),
    ("RQ4", "Held-out uncertainty", "How much uncertainty remains on the held-out test records (Wilson & bootstrap, Table 5).", "Check model quality"),
]
PAPER_REFERENCES = [
    ("[1]", "R. S. J. d. Baker and K. Yacef, 'The state of educational data mining in 2009: A review and future visions,' J. Educational Data Mining, 1(1), 3–17, 2009."),
    ("[2]", "G. W. Brier, 'Verification of forecasts expressed in terms of probability,' Monthly Weather Review, 78(1), 1–3, 1950."),
    ("[3]", "L. D. Brown, T. T. Cai and A. DasGupta, 'Interval estimation for a binomial proportion,' Statistical Science, 16(2), 101–133, 2001."),
    ("[4]", "P. Cortez and A. Silva, 'Using data mining to predict secondary school student performance,' Proc. EUROSIS FUBUTEC, pp. 5–12, 2008. UCI doi:10.24432/C5TG7T."),
    ("[5]", "H. Cramér, Mathematical Methods of Statistics, Princeton University Press, 1946."),
    ("[6]", "P. Domingos and M. Pazzani, 'On the optimality of the simple Bayesian classifier under zero-one loss,' Machine Learning, 29(2–3), 103–130, 1997."),
    ("[7]", "B. Efron, 'Bootstrap methods: Another look at the jackknife,' Annals of Statistics, 7(1), 1–26, 1979."),
    ("[8]", "T. Gneiting and A. E. Raftery, 'Strictly proper scoring rules, prediction, and estimation,' JASA, 102(477), 359–378, 2007."),
    ("[9]", "D. J. Hand and K. Yu, 'Idiot's Bayes: Not so stupid after all?' Int. Statistical Review, 69(3), 385–398, 2001."),
    ("[10]", "H. B. Mann and D. R. Whitney, 'On a test of whether one of two random variables is stochastically larger than the other,' Annals of Math. Statistics, 18(1), 50–60, 1947."),
    ("[11]", "A. Niculescu-Mizil and R. Caruana, 'Predicting good probabilities with supervised learning,' Proc. ICML, pp. 625–632, 2005."),
    ("[12]", "K. Pearson, 'On the criterion that a given system of deviations from the probable...', Philosophical Magazine, 50(302), 157–175, 1900."),
    ("[13]", "J. C. Platt, 'Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,' MIT Press, pp. 61–74, 1999."),
    ("[14]", "C. Romero and S. Ventura, 'Educational data mining: A review of the state of the art,' IEEE Trans. SMC Part C, 40(6), 601–618, 2010."),
    ("[15]", "E. B. Wilson, 'Probable inference, the law of succession, and statistical inference,' JASA, 22(158), 209–212, 1927."),
]
DATASET_NAME = "UCI Portuguese-language course"

FEATURES = ["absences", "studytime", "G1", "G2"]
EARLY_FEATURES = ["absences", "studytime"]  # known before any period grade
LABELS = ["School absences", "Weekly study-time band", "First-period marks (0–20)", "Second-period marks (0–20)"]
BOUNDS = {"absences": (0, 93), "studytime": (1, 4), "G1": (0, 20), "G2": (0, 20)}
# Fixed intervals are declared in advance, never learned from test data.
BINS = {"absences": [3, 10, 20], "studytime": [1.5, 2.5, 3.5], "G1": [5, 10, 15], "G2": [5, 10, 15]}
DEFAULTS = {"absences": 4, "studytime": 2, "G1": 12, "G2": 12}
TARGET, PASS_MARK, TARGET_MAX = "G3", 10, 20
# Hypothetical student used in the paper (section 3.2, Table 1).
PAPER_EXAMPLE = {"absences": 2, "studytime": 2, "G1": 8, "G2": 8}
LIMITATION = ("UCI records absences and study-time bands. It has no attendance percentage, exact study hours, "
              "or assignment scores. Previous marks are G1 and G2; neither is an assignment score.")
STUDY_BANDS = {1: "Less than 2 hours/week", 2: "2–5 hours/week", 3: "5–10 hours/week", 4: "More than 10 hours/week"}
