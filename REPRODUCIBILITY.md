# LightShift-PatchCore — Reproducibility & Peer Verification Guide

## 1. Overview
LightShift-PatchCore addresses distribution shift in industrial anomaly detection under changing lighting conditions by separating ranking performance (AUROC) from threshold calibration drift (FPR / F1 at fixed threshold):
- B1 (Invariant Memory Bank): Coreset-budgeted memory bank built with photometric augmentations.
- B2 (Feature Statistic Alignment): Per-channel mean/variance normalization (layer2 / layer3 of WideResNet-50-2).
- B3 (Conformal Threshold Calibration): Finite-sample marginal FPR guarantee (FPR <= alpha) via split-conformal quantile ceil((n+1)(1-alpha)) on n unlabeled target normal images.

## 2. Service & Repository Structure
- app.py: FastAPI inference & calibration service (/health, /predict, /calibrate, /metrics)
- Dockerfile: API container definition
- docker-compose.yml: Multi-service stack (lightshift-api, lightshift-ui, mlflow)
- requirements.txt: API Python dependencies
- log_experiments.py: MLflow experiment & artifact logger
- REPRODUCIBILITY.md: Peer reproduction instructions (GO/NO-GO 3)
- .github/workflows/ci.yml: Automated CI pipeline (pytest + syntax checks)
- artifacts/: Exported .pt weight bundles & thresholds_manifest.json
- tests/test_lightshift.py: Unit tests for toy metrics, B2 alignment, and B3 conformal coverage
- ui/app.py: Streamlit lighting-shift & score-drift dashboard

## 3. Staged Artifacts
Ensure artifacts/ contains the exported .pt bundles and threshold manifest:
- mvtec1_baseline_{bottle,tile,wood}_seed{42,123,456}_model_weights.pt (9 MVTec AD multi-seed checkpoints)
- mvtec2_{fruit_jelly,vial}_model_weights.pt (2 MVTec AD 2 external validation bundles)
- wood_patchcore_bundle.pt (WideResNet-50-2 layer2+layer3 vanilla and B1 banks)
- thresholds_manifest.json (calibrated thresholds across methods)

## 4. Quickstart with Docker Compose
From lightshift_service/:

    docker compose up -d --build
    docker compose ps

### Exposed Services
- FastAPI Inference Service: http://localhost:8000 (Swagger docs at http://localhost:8000/docs)
- Streamlit Drift Dashboard: http://localhost:8501
- MLflow Tracking UI: http://localhost:5050

Pretrained WideResNet-50-2 weights are persisted in the torch_hub_cache named Docker volume so subsequent restarts do not re-download weights.

## 5. Peer Verification Checklist (GO/NO-GO 3)
1. Health Check:
       curl -s http://localhost:8000/health
   Expected: "status": "ok" with 17 loaded models and 5 thresholded categories (bottle, fruit_jelly, tile, vial, wood).

2. Inference Smoke Test (/predict):
       curl -s -X POST "http://localhost:8000/predict?model_key=wood&method=b1%2Bb3" -F "file=@test_sample.png"
   Expected: JSON response with anomaly_score, threshold, is_anomaly, and latency_ms.

3. Conformal Recalibration (/calibrate):
       curl -s -X POST "http://localhost:8000/calibrate?model_key=wood&method=b1%2Bb3&alpha=0.05" -F "files=@test_sample.png"
   Expected: JSON response with calibrated_threshold and calibration_scores.

4. Service Metrics (/metrics):
       curl -s http://localhost:8000/metrics

5. Automated Unit Tests (pytest):
       docker compose exec -T lightshift-api pytest -v tests
   Expected: 3 passed (toy ranking/calibration metrics, B2 channel-statistic alignment, B3 conformal coverage).

6. MLflow Experiment Logging:
       Get-Content .\log_experiments.py | docker compose exec -T -e MLFLOW_TRACKING_URI=http://mlflow:5050 -e ARTIFACTS_DIR=/app/artifacts lightshift-api python -
   Expected: Runs visible at http://localhost:5050 under LightShift-PatchCore-Pilot-and-External.
