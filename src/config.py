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
