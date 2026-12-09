import io
import json
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image
from torchvision import models, transforms
from torchvision.models import Wide_ResNet50_2_Weights

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))
CATEGORIES = ["bottle", "wood", "tile", "fruit_jelly", "vial"]

IMG_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def normalize_method(method: Optional[str]) -> str:
    if not method:
        return "b1+b3"
    return method.strip().lower()


class PatchCoreRuntime:
    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone = models.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V2)
        self.backbone.to(self.device).eval()

        self.banks: dict[str, torch.Tensor] = {}
        self.thresholds: dict[str, dict[str, float]] = {}
        self._proj_cache: dict[tuple[int, int], torch.Tensor] = {}

        self.predict_count = 0
        self.calibrate_count = 0
        self.total_infer_ms = 0.0

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        manifest_path = self.artifacts_dir / "thresholds_manifest.json"
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as f:
                raw_manifest = json.load(f)
            if isinstance(raw_manifest, dict):
                for k, v in raw_manifest.items():
                    if isinstance(v, dict):
                        self.thresholds[k] = {
                            str(mk): float(mv)
                            for mk, mv in v.items()
                            if isinstance(mv, (int, float))
                        }

        for pt_file in sorted(self.artifacts_dir.glob("*.pt")):
            payload = torch.load(pt_file, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict):
                continue

            cat = payload.get("category")
            bank = payload.get("memory_bank")
            if bank is None:
                bank = payload.get("vanilla_memory_bank")
            if bank is None:
                bank = payload.get("b1_memory_bank")

            if cat and bank is not None:
                bank_tensor = torch.as_tensor(bank, dtype=torch.float32, device=self.device)
                if bank_tensor.ndim == 2:
                    key = pt_file.stem
                    self.banks[key] = bank_tensor
                    if cat not in self.banks:
                        self.banks[cat] = bank_tensor

            if cat and isinstance(payload.get("thresholds"), dict):
                merged = dict(self.thresholds.get(cat, {}))
                for mk, mv in payload["thresholds"].items():
                    if isinstance(mv, (int, float)):
                        merged[str(mk)] = float(mv)
                self.thresholds[cat] = merged

    def infer_category(self, model_key: str) -> str:
        return next((c for c in CATEGORIES if c in model_key), model_key)

    @torch.inference_mode()
    def extract_tokens(self, img: Image.Image) -> torch.Tensor:
        x = IMG_TRANSFORM(img.convert("RGB")).unsqueeze(0).to(self.device)
        feats: dict[str, torch.Tensor] = {}

        h2 = self.backbone.layer2.register_forward_hook(
            lambda _m, _i, out: feats.__setitem__("layer2", out)
        )
        h3 = self.backbone.layer3.register_forward_hook(
            lambda _m, _i, out: feats.__setitem__("layer3", out)
        )
        try:
            _ = self.backbone(x)
        finally:
            h2.remove()
            h3.remove()

        f2 = feats["layer2"].float()
        f3 = F.interpolate(
            feats["layer3"].float(),
            size=f2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cat_feat = torch.cat([f2, f3], dim=1)
        return cat_feat.flatten(2).transpose(1, 2).squeeze(0)

    def _project_tokens(self, tokens: torch.Tensor, target_dim: int) -> torch.Tensor:
        in_dim = tokens.shape[1]
        if in_dim == target_dim:
            return tokens
        cache_key = (in_dim, target_dim)
        if cache_key not in self._proj_cache:
            gen = torch.Generator(device="cpu").manual_seed(42)
            proj = torch.randn(
                (in_dim, target_dim), generator=gen, dtype=torch.float32
            ) / (in_dim**0.5)
            self._proj_cache[cache_key] = proj.to(device=self.device)
        return tokens @ self._proj_cache[cache_key]

    @torch.inference_mode()
    def compute_score(self, img: Image.Image, model_key: str) -> float:
        if model_key not in self.banks:
            raise KeyError(
                f"Unknown model/category '{model_key}'. Available: {sorted(self.banks.keys())}"
            )
        bank = self.banks[model_key]
        tokens = self._project_tokens(self.extract_tokens(img), bank.shape[1])

        best_dist = 0.0
        for start in range(0, tokens.shape[0], 1024):
            d = (
                torch.cdist(tokens[start : start + 1024], bank, p=2.0)
                .min(dim=1)
                .values.max()
                .item()
            )
            if d > best_dist:
                best_dist = float(d)
        return float(best_dist)

    def _resolve_threshold(self, category: str, method: str) -> Optional[float]:
        cat_thresh_map = self.thresholds.get(category, {})
        for candidate in (method, "b1+b3", "b2a+b3", "b3_only", "vanilla"):
            if candidate in cat_thresh_map:
                return float(cat_thresh_map[candidate])
        if cat_thresh_map:
            return float(next(iter(cat_thresh_map.values())))
        return None

    def score_image(
        self, img: Image.Image, model_key: str, method: str = "b1+b3"
    ) -> dict:
        method = normalize_method(method)
        t0 = time.perf_counter()
        best_dist = self.compute_score(img, model_key=model_key)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.predict_count += 1
        self.total_infer_ms += elapsed_ms

        cat_guess = self.infer_category(model_key)
        threshold = self._resolve_threshold(cat_guess, method)
        is_anomaly = bool(best_dist >= threshold) if threshold is not None else None

        return {
            "model_key": model_key,
            "category": cat_guess,
            "method": method,
            "anomaly_score": best_dist,
            "threshold": threshold,
            "is_anomaly": is_anomaly,
            "latency_ms": round(elapsed_ms, 2),
            "memory_bank_rows": int(self.banks[model_key].shape[0]),
            "memory_bank_dim": int(self.banks[model_key].shape[1]),
            "device": str(self.device),
        }

    def calibrate_from_images(
        self,
        images: list[Image.Image],
        model_key: str,
        method: str = "b1+b3",
        alpha: float = 0.05,
    ) -> dict:
        if model_key not in self.banks:
            raise KeyError(
                f"Unknown model/category '{model_key}'. Available: {sorted(self.banks.keys())}"
            )
        if not images:
            raise ValueError("At least one calibration image is required.")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be between 0 and 1 (exclusive).")

        method = normalize_method(method)
        scores = [self.compute_score(img, model_key=model_key) for img in images]
        sorted_scores = sorted(scores)
        n = len(sorted_scores)
        # Conformal split quantile index: ceil((n + 1) * (1 - alpha)) clamped to [0, n - 1]
        idx = min(n - 1, max(0, int(((n + 1) * (1.0 - alpha)) + 0.999999) - 1))
        new_threshold = float(sorted_scores[idx])

        cat_guess = self.infer_category(model_key)
        cat_map = dict(self.thresholds.get(cat_guess, {}))
        cat_map[method] = new_threshold
        self.thresholds[cat_guess] = cat_map
        self.calibrate_count += 1

        return {
            "model_key": model_key,
            "category": cat_guess,
            "method": method,
            "alpha": alpha,
            "num_samples": n,
            "calibration_scores": scores,
            "calibrated_threshold": new_threshold,
        }


app = FastAPI(title="LightShift PatchCore Inference API", version="1.0.0")
runtime = PatchCoreRuntime(ARTIFACTS_DIR)


def _decode_upload(raw_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        return img
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


@app.get("/health")
def health() -> dict:
    categories_with_thresholds = sorted(
        cat for cat, tmap in runtime.thresholds.items() if len(tmap) > 0
    )
    return {
        "status": "ok",
        "device": str(runtime.device),
        "artifacts_dir": str(runtime.artifacts_dir),
        "loaded_models": sorted(runtime.banks.keys()),
        "categories_with_thresholds": categories_with_thresholds,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_key: str = Query(..., description="Model key or category name"),
    method: str = Query("b1+b3", description="Thresholding method key"),
) -> dict:
    raw = await file.read()
    img = _decode_upload(raw)
    try:
        return runtime.score_image(img, model_key=model_key, method=method)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/calibrate")
async def calibrate(
    files: list[UploadFile] = File(...),
    model_key: str = Query(..., description="Model key or category name"),
    method: str = Query("b1+b3", description="Thresholding method key"),
    alpha: float = Query(0.05, gt=0.0, lt=1.0, description="Miscoverage rate alpha"),
) -> dict:
    images: list[Image.Image] = []
    for upload in files:
        raw = await upload.read()
        images.append(_decode_upload(raw))
    try:
        return runtime.calibrate_from_images(
            images=images, model_key=model_key, method=method, alpha=alpha
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/metrics")
def metrics() -> dict:
    avg_ms = (
        round(runtime.total_infer_ms / runtime.predict_count, 2)
        if runtime.predict_count > 0
        else 0.0
    )
    return {
        "predict_count": runtime.predict_count,
        "calibrate_count": runtime.calibrate_count,
        "total_infer_ms": round(runtime.total_infer_ms, 2),
        "avg_infer_ms": avg_ms,
        "loaded_models_count": len(runtime.banks),
        "device": str(runtime.device),
    }