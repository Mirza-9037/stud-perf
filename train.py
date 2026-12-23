"""Train, evaluate and save the complete pass/fail experiment."""
from __future__ import annotations

from datetime import datetime, timezone
import joblib
from threadpoolctl import threadpool_limits
from src.config import ROOT
from src.data import load_data
from src.evaluation import run_experiment
from src.reporting import statistical_analysis, write_reports


def train() -> dict:
    frame, y, metadata = load_data()
    with threadpool_limits(limits=2):
        bundle = run_experiment(frame, y)
    metadata["trained_at_utc"] = datetime.now(timezone.utc).isoformat()
    bundle["metadata"] = metadata
    bundle["schema_version"] = 4
    # Only aggregated statistics and trained models are serialized, no student rows.
    ix = bundle["train_indices"]
    bundle["statistics"] = statistical_analysis(frame.iloc[ix], y.iloc[ix])
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / "models" / "model_bundle.joblib")
    write_reports(bundle, ROOT / "reports")
    print(f"Selected: {bundle['model_name']} | {metadata['target_definition']}")
    print(bundle["baselines"].to_string(index=False))
    return bundle


if __name__ == "__main__":
    train()
