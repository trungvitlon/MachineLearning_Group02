from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.data.loader import load_and_split_data
from src.utils.config import PROJECT_ROOT, load_config

FEATURE_LABELS_VI = {
    "num__person_age": "Tuổi khách hàng",
    "num__person_income": "Thu nhập hằng năm",
    "num__person_emp_length": "Số năm kinh nghiệm làm việc",
    "num__loan_amnt": "Số tiền vay",
    "num__loan_int_rate": "Lãi suất khoản vay (%)",
    "num__loan_percent_income": "Tỷ lệ khoản vay trên thu nhập",
    "num__cb_person_cred_hist_length": "Độ dài lịch sử tín dụng",
    "num__interest_burden": "Gánh nặng tiền lãi ước tính",
    "num__emp_to_age_ratio": "Tỷ lệ thâm niên trên độ tuổi lao động",
    "cat__person_home_ownership_RENT": "Tình trạng nhà ở: Thuê nhà (RENT)",
    "cat__person_home_ownership_OWN": "Tình trạng nhà ở: Sở hữu nhà riêng (OWN)",
    "cat__person_home_ownership_MORTGAGE": "Tình trạng nhà ở: Thế chấp (MORTGAGE)",
    "cat__cb_person_default_on_file_Y": "Từng có lịch sử vỡ nợ trước đây (Y)",
    "cat__cb_person_default_on_file_N": "Chưa từng vỡ nợ trước đây (N)",
}


def _pretty_feature_name(raw_name: str) -> str:
    if raw_name in FEATURE_LABELS_VI:
        return FEATURE_LABELS_VI[raw_name]
    if raw_name.startswith("cat__loan_grade_"):
        return f"Hạng khoản vay: {raw_name.split('_')[-1]}"
    if raw_name.startswith("cat__loan_intent_"):
        return f"Mục đích vay: {raw_name.replace('cat__loan_intent_', '')}"
    return raw_name.replace("num__", "").replace("cat__", "")


def transform_for_shap(pipeline, X_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Chạy dữ liệu thô qua FeatureEngineer và Preprocessor trong Pipeline."""
    X_fe = pipeline.named_steps["features"].transform(X_df)
    prep = pipeline.named_steps["preprocessor"]
    X_trans = prep.transform(X_fe)
    feature_names = list(prep.get_feature_names_out())
    return X_trans, feature_names


def create_explainer(pipeline):
    """Khởi tạo SHAP TreeExplainer cho mô hình cây bên trong Pipeline."""
    model = pipeline.named_steps["model"]
    return shap.TreeExplainer(model)


def _extract_positive_shap(explainer, X_trans: np.ndarray) -> tuple[float, np.ndarray]:
    """Lấy (base_value, shap_values_2d) cho lớp nợ xấu (= 1) an toàn với mọi phiên bản shap/lgbm."""
    raw_sv = explainer.shap_values(X_trans)
    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[1], dtype=float)
    elif np.asarray(raw_sv).ndim == 3:
        sv = np.asarray(raw_sv)[:, :, 1].astype(float)
    else:
        sv = np.asarray(raw_sv, dtype=float)

    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        base_val = float(ev[1] if len(ev) > 1 else ev[0])
    else:
        base_val = float(ev)
    return base_val, sv


def explain_single(pipeline, explainer, row_df: pd.DataFrame, top_k: int = 3) -> dict:
    """Giải thích cục bộ cho 1 hồ sơ vay và sinh Reason Codes tiếng Việt."""
    X_trans, feature_names = transform_for_shap(pipeline, row_df.iloc[:1])
    base_val, sv_2d = _extract_positive_shap(explainer, X_trans)
    sv = sv_2d[0]

    items = [
        {"feature": f, "label_vi": _pretty_feature_name(f), "shap_value": float(v)}
        for f, v in zip(feature_names, sv)
    ]
    top_risk = sorted([x for x in items if x["shap_value"] > 0], key=lambda x: x["shap_value"], reverse=True)[:top_k]
    top_prot = sorted([x for x in items if x["shap_value"] < 0], key=lambda x: x["shap_value"])[:top_k]

    reasons = []
    for r in top_risk:
        reasons.append(f"🔴 Tăng rủi ro: {r['label_vi']} (SHAP = {r['shap_value']:+.3f})")
    for p in top_prot:
        reasons.append(f"🟢 Giảm rủi ro: {p['label_vi']} (SHAP = {p['shap_value']:+.3f})")

    return {
        "base_value": base_val,
        "shap_values": sv,
        "feature_names": feature_names,
        "top_risk_factors": top_risk,
        "top_protective_factors": top_prot,
        "reason_codes_vi": reasons,
    }


def explain_global(pipeline, X_sample: pd.DataFrame, max_display: int = 15) -> tuple[Path, Path]:
    """Vẽ và lưu SHAP Beeswarm và Feature Importance Bar Plot."""
    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    explainer = create_explainer(pipeline)
    X_trans, feature_names = transform_for_shap(pipeline, X_sample)
    base_val, sv_2d = _extract_positive_shap(explainer, X_trans)
    pretty_names = [_pretty_feature_name(f) for f in feature_names]

    exp = shap.Explanation(
        values=sv_2d,
        base_values=np.full(len(sv_2d), base_val),
        data=X_trans,
        feature_names=pretty_names,
    )

    # 1. Beeswarm plot
    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(exp, max_display=max_display, show=False)
    beeswarm_path = figures_dir / "shap_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Bar importance plot
    plt.figure(figsize=(9, 6))
    shap.plots.bar(exp, max_display=max_display, show=False)
    bar_path = figures_dir / "shap_importance.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Waterfall mẫu cho hồ sơ đầu tiên
    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(exp[0], max_display=10, show=False)
    plt.savefig(figures_dir / "shap_waterfall_sample.png", dpi=150, bbox_inches="tight")
    plt.close()

    return beeswarm_path, bar_path


if __name__ == "__main__":
    config = load_config()
    _, X_test, _, _ = load_and_split_data(config)
    pipe = joblib.load(PROJECT_ROOT / "models" / "lightgbm.joblib")

    sample = X_test.sample(n=min(1000, len(X_test)), random_state=config["project"]["random_state"])
    beeswarm_path, bar_path = explain_global(pipe, sample)

    explainer = create_explainer(pipe)
    single_res = explain_single(pipe, explainer, X_test.iloc[[0]])
    print("=== GIẢI THÍCH CỤC BỘ HỒ SƠ MẪU #0 ===")
    for line in single_res["reason_codes_vi"]:
        print(" ", line)
    print(f"\nĐã lưu ảnh SHAP tại:\n  - {beeswarm_path}\n  - {bar_path}")