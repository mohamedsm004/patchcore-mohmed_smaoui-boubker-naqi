import json
import os
from pathlib import Path

import mlflow
import pandas as pd
import torch

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5050")
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))
EXPERIMENT_NAME = "LightShift-PatchCore-Pilot-and-External"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

for pt_file in sorted(ARTIFACTS_DIR.glob("*.pt")):
    payload = torch.load(pt_file, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        continue
    cat = str(payload.get("category", "unknown"))
    bank = payload.get("memory_bank")
    if bank is None:
        bank = payload.get("vanilla_memory_bank")
    if bank is None:
        bank = payload.get("b1_memory_bank")
    thresholds = payload.get("thresholds", {})

    with mlflow.start_run(run_name=f"artifact_{pt_file.stem}"):
        mlflow.log_param("artifact_file", pt_file.name)
        mlflow.log_param("category", cat)
        mlflow.log_param("source_ckpt", str(payload.get("source_ckpt", "bundle")))
        if bank is not None and hasattr(bank, "shape"):
            mlflow.log_metric("memory_bank_rows", int(bank.shape[0]))
            mlflow.log_metric("memory_bank_dim", int(bank.shape[1]))
        if isinstance(thresholds, dict):
            for method_name, val in thresholds.items():
                if isinstance(val, (int, float)):
                    safe_name = str(method_name).replace("+", "_plus_")
                    mlflow.log_metric(f"threshold_{safe_name}", float(val))

manifest_path = ARTIFACTS_DIR / "thresholds_manifest.json"
if manifest_path.exists():
    with mlflow.start_run(run_name="thresholds_manifest_summary"):
        mlflow.log_artifact(str(manifest_path))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for cat, tmap in manifest.items():
            if isinstance(tmap, dict):
                for m, v in tmap.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"{cat}_{m.replace('+', '_plus_')}", float(v))

csv_files = list(ARTIFACTS_DIR.glob("*.csv")) + list(ARTIFACTS_DIR.parent.glob("*.csv"))
for csv_file in sorted(set(csv_files)):
    with mlflow.start_run(run_name=f"eval_table_{csv_file.stem}"):
        mlflow.log_artifact(str(csv_file))
        try:
            df = pd.read_csv(csv_file)
            mlflow.log_metric("num_rows", len(df))
            for col in df.select_dtypes(include="number").columns:
                mlflow.log_metric(f"mean_{col}", float(df[col].mean()))
        except Exception as exc:
            mlflow.set_tag("csv_parse_warning", str(exc))

print(f"Logged artifacts and tables to MLflow at {TRACKING_URI} under '{EXPERIMENT_NAME}'.")
