# LightShift-PatchCore — Step-by-Step Usage Guide

## 1. Prerequisites
- Docker Desktop installed and running.
- Staged weight bundles (`.pt`) and `thresholds_manifest.json` inside `./artifacts/`.

## 2. Start the Stack
From `lightshift_service/`, launch all services in the background and verify their status:

    docker compose up -d
    docker compose ps

Expected active services:
- `lightshift-patchcore-api` on `http://localhost:8000` (Swagger UI: `http://localhost:8000/docs`)
- `lightshift-patchcore-ui` on `http://localhost:8501`
- `lightshift-mlflow` on `http://localhost:5050`

## 3. Verify API Health
Confirm that all models and category thresholds are loaded:

    curl.exe -s http://localhost:8000/health

## 4. Run Anomaly Detection (`/predict`)
Send a single image to `/predict` by specifying `model_key` (`wood`, `bottle`, `tile`, `fruit_jelly`, or `vial`) and `method` (`vanilla`, `b1`, `b2`, `b3`, `b1+b3`, `b2+b3`, etc.):

    curl.exe -s -X POST "http://localhost:8000/predict?model_key=wood&method=b1%2Bb3" -F "file=@path\to\test_image.png"

Output fields:
- `anomaly_score`: Image-level PatchCore distance score.
- `threshold`: Decision threshold for the chosen category and method.
- `is_anomaly`: `true` if `anomaly_score > threshold`, else `false`.
- `latency_ms`: End-to-end inference time in milliseconds.

## 5. Recalibrate Thresholds Under Lighting Shift (`/calibrate`)
When deployment lighting shifts, provide a small batch of unlabeled normal target-domain images (`n` samples) and a target false-positive rate `alpha` (e.g., `0.05`) to compute a split-conformal threshold:

    curl.exe -s -X POST "http://localhost:8000/calibrate?model_key=wood&method=b1%2Bb3&alpha=0.05" -F "files=@normal_1.png" -F "files=@normal_2.png"

## 6. Inspect Service Metrics (`/metrics`)
View cumulative request counts, latency statistics, and active model keys:

    curl.exe -s http://localhost:8000/metrics

## 7. Use the Streamlit Drift Dashboard
1. Open `http://localhost:8501` in your browser.
2. Select a category/model bundle and adaptation method.
3. Upload normal reference images or test samples to inspect anomaly scores, compare against calibrated thresholds, and visualize score drift under lighting shifts.

## 8. Track & Compare Experiments in MLflow
1. Open `http://localhost:5050` and select the `LightShift-PatchCore-Pilot-and-External` experiment.
2. To log new `.pt` bundles or CSV evaluation tables into MLflow:

       Get-Content .\log_experiments.py | docker compose exec -T -e MLFLOW_TRACKING_URI=http://mlflow:5050 -e ARTIFACTS_DIR=/app/artifacts lightshift-api python -

## 9. Run Automated Unit Tests
Execute the `pytest` suite inside the API container:

    docker compose exec -T lightshift-api pytest -v tests

## 10. Stop or Restart Services
- Stop containers without deleting cached weights (`torch_hub_cache`) or MLflow runs (`mlflow_data`):

      docker compose stop

- Start them again later:

      docker compose start
