from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.loader import load_and_split_data
from src.modeling.calibration import adjust_prior, calibrate_proba
from src.utils.config import PROJECT_ROOT, load_config


def prob_to_score(pd_calibrated, config: dict | None = None) -> np.ndarray:
    """
    Quy đổi xác suất nợ xấu (sau hiệu chuẩn) sang Điểm tín dụng (300 - 850) theo công thức PDO.
    """
    sc_cfg = (config or {}).get("scorecard", {})
    base_score = float(sc_cfg.get("base_score", 600))
    base_odds = float(sc_cfg.get("base_odds", 50))
    pdo = float(sc_cfg.get("pdo", 20))
    min_score = int(sc_cfg.get("min_score", 300))
    max_score = int(sc_cfg.get("max_score", 850))

    eps = 1e-6
    p = np.clip(np.asarray(pd_calibrated, dtype=float), eps, 1.0 - eps)
    odds_good = (1.0 - p) / p

    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    scores = offset + factor * np.log(odds_good)
    return np.clip(np.round(scores), min_score, max_score).astype(int)


def assign_risk_grade(score: int) -> dict:
    """Phân hạng rủi ro A -> E và khuyến nghị duyệt vay."""
    s = int(score)
    if s >= 750:
        return {"grade": "A", "label": "Rất tốt", "decision": "Duyệt tự động (ưu đãi)", "color": "#16a34a"}
    if s >= 670:
        return {"grade": "B", "label": "Tốt", "decision": "Duyệt chuẩn", "color": "#22c55e"}
    if s >= 580:
        return {"grade": "C", "label": "Trung bình", "decision": "Thẩm định bổ sung", "color": "#eab308"}
    if s >= 500:
        return {"grade": "D", "label": "Rủi ro cao", "decision": "Yêu cầu tài sản đảm bảo / Giảm hạn mức", "color": "#f97316"}
    return {"grade": "E", "label": "Rủi ro rất cao", "decision": "Từ chối duyệt vay", "color": "#dc2626"}


def validate_scorecard(y_true, scores) -> pd.DataFrame:
    """Kiểm chứng tỷ lệ nợ xấu thực tế theo từng hạng A -> E (phải tăng dần từ A đến E)."""
    df = pd.DataFrame({
        "y_true": np.asarray(y_true, dtype=int),
        "score": np.asarray(scores, dtype=int),
    })
    df["grade"] = df["score"].apply(lambda s: assign_risk_grade(s)["grade"])

    grade_order = ["A", "B", "C", "D", "E"]
    summary = (
        df.groupby("grade", as_index=False)
        .agg(count=("y_true", "size"), bad_count=("y_true", "sum"))
    )
    summary["bad_rate_pct"] = (summary["bad_count"] / summary["count"] * 100).round(2)
    summary["grade"] = pd.Categorical(summary["grade"], categories=grade_order, ordered=True)
    return summary.sort_values("grade").reset_index(drop=True)


def plot_score_distribution(y_true, scores) -> Path:
    """Vẽ biểu đồ phân phối Điểm tín dụng giữa nhóm Khách hàng Tốt (0) và Nợ xấu (1)."""
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({
        "score": np.asarray(scores, dtype=int),
        "Nhóm": np.where(np.asarray(y_true) == 0, "0 - Khách hàng Tốt", "1 - Nợ xấu"),
    })

    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(
        data=df, x="score", hue="Nhóm", bins=35, kde=True, stat="density",
        common_norm=False, palette={"0 - Khách hàng Tốt": "#2ecc71", "1 - Nợ xấu": "#e74c3c"},
        alpha=0.45, ax=ax,
    )
    for boundary in [500, 580, 670, 750]:
        ax.axvline(boundary, color="gray", linestyle="--", lw=1, alpha=0.6)

    ax.set_xlabel("Điểm tín dụng (300 - 850)")
    ax.set_ylabel("Mật độ phân phối")
    ax.set_title("Phân phối Điểm tín dụng giữa Khách hàng Tốt và Nợ xấu (LightGBM)")
    ax.grid(alpha=0.25)

    out_path = figures_dir / "score_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    config = load_config()
    _, _, y_train, _ = load_and_split_data(config)
    pi_real = float(y_train.mean())

    proba_path = PROJECT_ROOT / "reports" / "results" / "lightgbm_test_proba.csv"
    df_proba = pd.read_csv(proba_path)

    cal_path = PROJECT_ROOT / "models" / "calibrator.joblib"
    if cal_path.exists():
        calibrator = joblib.load(cal_path)
        pd_cal = calibrate_proba(df_proba["y_proba"], calibrator)
    else:
        pd_cal = adjust_prior(df_proba["y_proba"], pi_real=pi_real, pi_train=0.5)
    scores = prob_to_score(pd_cal, config=config)

    val_df = validate_scorecard(df_proba["y_true"], scores)
    out_csv = PROJECT_ROOT / "reports" / "results" / "scorecard_validation.csv"
    val_df.to_csv(out_csv, index=False)

    plot_path = plot_score_distribution(df_proba["y_true"], scores)

    print("=== KIỂM CHỨNG THANG ĐIỂM TÍN DỤNG (HẠNG A -> E) ===")
    print(val_df.to_string(index=False))
    print(f"\nĐã lưu bảng kiểm chứng: {out_csv}")
    print(f"Đã lưu biểu đồ phân phối điểm: {plot_path}")