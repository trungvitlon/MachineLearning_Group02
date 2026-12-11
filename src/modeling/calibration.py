import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data.loader import load_and_split_data
from src.utils.config import PROJECT_ROOT, load_config


def adjust_prior(y_proba, pi_real: float, pi_train: float = 0.5) -> np.ndarray:
    """Hiệu chỉnh xác suất Bayes Prior (giữ lại để đối chiếu & fallback)."""
    eps = 1e-6
    p = np.clip(np.asarray(y_proba, dtype=float), eps, 1.0 - eps)
    odds_smote = p / (1.0 - p)
    prior_ratio = (pi_real / (1.0 - pi_real)) / (pi_train / (1.0 - pi_train))
    odds_real = odds_smote * prior_ratio
    return odds_real / (1.0 + odds_real)


def fit_isotonic_calibrator(
    pipeline,
    X_train,
    y_train,
    cv_folds: int = 5,
    random_state: int = 42,
) -> IsotonicRegression:
    """Fit Isotonic Regression trên xác suất Out-of-Fold của X_train (chống rò rỉ dữ liệu)."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_proba = cross_val_predict(
        clone(pipeline), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
    iso.fit(oof_proba, y_train)
    return iso


def calibrate_proba(y_proba, calibrator: IsotonicRegression) -> np.ndarray:
    """Biến đổi xác suất thô sang xác suất hiệu chuẩn bằng Isotonic calibrator."""
    p = np.asarray(y_proba, dtype=float)
    return np.clip(calibrator.predict(p), 1e-6, 1.0 - 1e-6)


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
    y_proba_iso,
    y_proba_prior=None,
    model_name: str = "lightgbm",
    n_bins: int = 10,
) -> Path:
    """Vẽ Reliability Diagram so sánh: Raw SMOTE vs. Prior Bayes vs. Isotonic (OOF)."""
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Hiệu chuẩn hoàn hảo")

    pt_raw, pp_raw = calibration_curve(y_true, y_proba_raw, n_bins=n_bins)
    ax.plot(pp_raw, pt_raw, "o-", color="#e74c3c", lw=2,
            label=f"Trước hiệu chuẩn / SMOTE (Brier={brier_score_loss(y_true, y_proba_raw):.4f})")

    if y_proba_prior is not None:
        pt_pr, pp_pr = calibration_curve(y_true, y_proba_prior, n_bins=n_bins)
        ax.plot(pp_pr, pt_pr, "^--", color="#f39c12", lw=1.8, alpha=0.85,
                label=f"Bayes Prior Adjustment (Brier={brier_score_loss(y_true, y_proba_prior):.4f})")

    pt_iso, pp_iso = calibration_curve(y_true, y_proba_iso, n_bins=n_bins)
    ax.plot(pp_iso, pt_iso, "s-", color="#27ae60", lw=2.3,
            label=f"Isotonic Calibration OOF (Brier={brier_score_loss(y_true, y_proba_iso):.4f})")

    ax.set_xlabel("Xác suất dự đoán trung bình")
    ax.set_ylabel("Tỷ lệ nợ xấu thực tế")
    ax.set_title(f"Calibration Curve (So sánh phương pháp hiệu chuẩn) — {model_name}")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    out_path = figures_dir / "calibration_curve.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    config = load_config()
    X_train, _, y_train, _ = load_and_split_data(config)
    pi_real = float(y_train.mean())

    pipe = joblib.load(PROJECT_ROOT / "models" / "lightgbm.joblib")
    calibrator = fit_isotonic_calibrator(
        pipe, X_train, y_train,
        cv_folds=config["modeling"].get("cv_folds", 5),
        random_state=config["project"]["random_state"],
    )
    cal_path = PROJECT_ROOT / "models" / "calibrator.joblib"
    joblib.dump(calibrator, cal_path)

    df_proba = pd.read_csv(PROJECT_ROOT / "reports" / "results" / "lightgbm_test_proba.csv")
    y_proba_prior = adjust_prior(df_proba["y_proba"], pi_real=pi_real, pi_train=0.5)
    y_proba_iso = calibrate_proba(df_proba["y_proba"], calibrator)

    summary = evaluate_calibration(df_proba["y_true"], df_proba["y_proba"], y_proba_iso)
    summary["brier_prior"] = round(float(brier_score_loss(df_proba["y_true"], y_proba_prior)), 4)
    summary["method"] = "isotonic_oof"
    summary["pi_real"] = round(pi_real, 4)
    summary["model"] = "lightgbm"

    out_json = PROJECT_ROOT / "reports" / "results" / "calibration_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_path = plot_calibration_curve(
        df_proba["y_true"], df_proba["y_proba"], y_proba_iso, y_proba_prior, "lightgbm"
    )

    print("=== KẾT QUẢ HIỆU CHUẨN XÁC SUẤT (ISOTONIC OOF vs PRIOR vs RAW) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"Đã lưu calibrator tại: {cal_path}")
    print(f"Đã lưu biểu đồ tại:    {plot_path}")