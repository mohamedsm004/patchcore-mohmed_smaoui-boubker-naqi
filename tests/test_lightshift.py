import math
import numpy as np
import torch


def compute_toy_ranking_and_calibration(scores: np.ndarray, labels: np.ndarray, threshold: float):
    """Toy binary metrics: AUROC-like pairwise rank accuracy, precision, recall, F1, and FPR."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(p > n) + 0.5 * float(p == n) for p in pos for n in neg)
    auroc = wins / (len(pos) * len(neg)) if (len(pos) and len(neg)) else 0.5

    preds = (scores >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / len(neg) if len(neg) > 0 else 0.0
    return {"auroc": auroc, "precision": precision, "recall": recall, "f1": f1, "fpr": fpr}


def align_channel_stats(target_feats: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """B2-style per-channel mean/std alignment across spatial/patch tokens (N, C)."""
    cur_mean = target_feats.mean(dim=0, keepdim=True)
    cur_std = target_feats.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)
    ref_std_safe = ref_std.clamp_min(eps)
    return (target_feats - cur_mean) / cur_std * ref_std_safe + ref_mean


def conformal_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """B3 split-conformal quantile: ceil((n + 1) * (1 - alpha))-th largest score."""
    n = len(cal_scores)
    rank = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    sorted_scores = np.sort(cal_scores)
    return float(sorted_scores[rank - 1])


def test_toy_metrics_separation():
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    labels = np.array([0, 0, 0, 1, 1, 1])
    metrics = compute_toy_ranking_and_calibration(scores, labels, threshold=0.5)
    assert metrics["auroc"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["fpr"] == 0.0


def test_b2_statistic_alignment_restores_mean_and_std():
    torch.manual_seed(42)
    ref_tokens = torch.randn(196, 64) * 1.5 + 2.0
    ref_mean = ref_tokens.mean(dim=0, keepdim=True)
    ref_std = ref_tokens.std(dim=0, keepdim=True, unbiased=False)

    # Simulate lighting shift (scale + bias)
    shifted_tokens = ref_tokens * 3.7 - 8.5
    aligned_tokens = align_channel_stats(shifted_tokens, ref_mean, ref_std)

    assert torch.allclose(aligned_tokens.mean(dim=0, keepdim=True), ref_mean, atol=1e-4)
    assert torch.allclose(aligned_tokens.std(dim=0, keepdim=True, unbiased=False), ref_std, atol=1e-4)


def test_b3_conformal_coverage_on_simulated_exchangeable_scores():
    rng = np.random.default_rng(123)
    alpha = 0.10
    n_cal = 50
    n_test = 500
    trials = 40
    empirical_fprs = []

    for _ in range(trials):
        cal = rng.normal(loc=10.0, scale=1.0, size=n_cal)
        test_normal = rng.normal(loc=10.0, scale=1.0, size=n_test)
        thresh = conformal_threshold(cal, alpha=alpha)
        empirical_fprs.append(float((test_normal > thresh).mean()))

    mean_fpr = float(np.mean(empirical_fprs))
    # Marginal FPR under exchangeability should stay near alpha (~0.10) with small-sample slack
    assert mean_fpr <= alpha + 0.05
    assert mean_fpr >= max(0.0, alpha - 0.05)
