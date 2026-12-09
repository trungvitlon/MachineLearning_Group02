import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from src.data.loader import load_and_split_data
from src.utils.config import PROJECT_ROOT, load_config


def adjust_prior(y_proba, pi_real: float, pi_train: float = 0.5) -> np.ndarray:
    """
    Hiệu chỉnh xác suất dự đoán sau SMOTE về đúng tỷ lệ nợ xấu thực tế (Bayes Prior Adjustment).
    """
    eps = 1e-6
    p = np.clip(np.asarray(y_proba, dtype=float), eps, 1.0 - eps)
    odds_smote = p / (1.0 - p)
    prior_ratio = (pi_real / (1.0 - pi_real)) / (pi_train / (1.0 - pi_train))
    odds_real = odds_smote * prior_ratio
    return odds_real / (1.0 + odds_real)


def evaluate_calibration(y_true, y_proba_raw, y_proba_cal) -> dict:
    """Đánh giá chất lượng hiệu chuẩn bằng Brier Score và xác suất trung bình."""
    y_true_arr = np.asarray(y_true, dtype=int)
    p_raw = np.asarray(y_proba_raw, dtype=float)
    p_cal = np.asarray(y_proba_cal, dtype=float)

    return {
        "brier_raw": round(float(brier_score_loss(y_true_arr, p_raw)), 4),
        "brier_cal": round(float(brier_score_loss(y_true_arr, p_cal)), 4),
        "mean_pred_raw": round(float(p_raw.mean()), 4),
        "mean_pred_cal": round(float(p_cal.mean()), 4),
        "actual_rate": round(float(y_true_arr.mean()), 4),
    }


def plot_calibration_curve(
    y_true,
    y_proba_raw,
    y_proba_cal,
    model_name: str = "lightgbm",
    n_bins: int = 10,
) -> Path:
    """Vẽ Reliability Diagram so sánh trước & sau hiệu chuẩn xác suất."""
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    prob_true_raw, prob_pred_raw = calibration_curve(y_true, y_proba_raw, n_bins=n_bins)
    prob_true_cal, prob_pred_cal = calibration_curve(y_true, y_proba_cal, n_bins=n_bins)

    brier_raw = brier_score_loss(y_true, y_proba_raw)
    brier_cal = brier_score_loss(y_true, y_proba_cal)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Hiệu chuẩn hoàn hảo")
    ax.plot(prob_pred_raw, prob_true_raw, "o-", color="#e74c3c", lw=2,
            label=f"Trước hiệu chuẩn / SMOTE (Brier={brier_raw:.4f})")
    ax.plot(prob_pred_cal, prob_true_cal, "s-", color="#27ae60", lw=2,
            label=f"Sau hiệu chuẩn Prior (Brier={brier_cal:.4f})")

    ax.set_xlabel("Xác suất dự đoán trung bình")
    ax.set_ylabel("Tỷ lệ nợ xấu thực tế")
    ax.set_title(f"Calibration Curve (Reliability Diagram) — {model_name}")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    out_path = figures_dir / "calibration_curve.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    config = load_config()
    _, _, y_train, _ = load_and_split_data(config)
    pi_real = float(y_train.mean())

    proba_path = PROJECT_ROOT / "reports" / "results" / "lightgbm_test_proba.csv"
    df_proba = pd.read_csv(proba_path)

    y_proba_cal = adjust_prior(df_proba["y_proba"], pi_real=pi_real, pi_train=0.5)
    summary = evaluate_calibration(df_proba["y_true"], df_proba["y_proba"], y_proba_cal)
    summary["pi_real"] = round(pi_real, 4)
    summary["model"] = "lightgbm"

    out_json = PROJECT_ROOT / "reports" / "results" / "calibration_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_path = plot_calibration_curve(df_proba["y_true"], df_proba["y_proba"], y_proba_cal, "lightgbm")

    print("=== KẾT QUẢ HIỆU CHUẨN XÁC SUẤT (LightGBM) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Đã lưu biểu đồ tại: {plot_path}")