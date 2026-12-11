"""Chạy từ thư mục gốc: streamlit run app/main.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from app.components.charts import plot_credit_score_gauge, plot_local_shap_bar
from app.components.lightgbm_ui import CATEGORIES, prepare_inputs
from src.modeling.calibration import adjust_prior, calibrate_proba
from src.scoring.explainability import create_explainer, explain_single
from src.scoring.scorecard import assign_risk_grade, prob_to_score
from src.utils.config import PROJECT_ROOT, load_config

PI_REAL_DEFAULT = 0.2187

SAMPLE_PROFILES = {
    "Hồ sơ Tốt (Hạng A/B)": dict(age=32, income=95000.0, amount=8000.0, emp=8.0, hist=9, rate=7.5, home="OWN", intent="EDUCATION", grade="A", default="N"),
    "Hồ sơ Trung bình (Hạng C)": dict(age=27, income=52000.0, amount=12000.0, emp=3.0, hist=4, rate=12.5, home="MORTGAGE", intent="PERSONAL", grade="C", default="N"),
    "Hồ sơ Rủi ro cao (Hạng E)": dict(age=23, income=24000.0, amount=14000.0, emp=1.0, hist=2, rate=18.5, home="RENT", intent="DEBTCONSOLIDATION", grade="F", default="Y"),
}


@st.cache_resource
def load_model_and_explainer(model_path: str):
    pipe = joblib.load(model_path)
    explainer = create_explainer(pipe)
    cal_path = Path(model_path).with_name("calibrator.joblib")
    calibrator = joblib.load(cal_path) if cal_path.exists() else None
    return pipe, explainer, calibrator


def predict_full(pipe, df_in: pd.DataFrame, config: dict, calibrator=None, pi_real: float = PI_REAL_DEFAULT):
    pd_raw = pipe.predict_proba(df_in)[:, 1]
    pd_cal = calibrate_proba(pd_raw, calibrator) if calibrator is not None else adjust_prior(pd_raw, pi_real=pi_real, pi_train=0.5)
    scores = prob_to_score(pd_cal, config=config)
    return pd_raw, pd_cal, scores


def main():
    st.set_page_config(page_title="Hệ thống Chấm điểm Tín dụng & Dự đoán Nợ xấu", layout="wide")
    st.title("Hệ thống Dự đoán Rủi ro Nợ xấu & Chấm điểm Tín dụng (Credit Scoring)")
    st.caption("Champion Model: LightGBM (ROC-AUC 0.9465 · Gini 0.8930) · Calibration + PDO Scorecard (300–850) + SHAP")

    config = load_config()
    models_dir = Path(config["paths"]["models_dir"])
    if not models_dir.is_absolute():
        models_dir = PROJECT_ROOT / models_dir
    model_path = models_dir / "lightgbm.joblib"
    if not model_path.exists():
        st.error("Chưa tìm thấy `models/lightgbm.joblib`. Hãy tạo file model trước khi chạy giao diện.")
        return

    pipe, explainer, calibrator = load_model_and_explainer(str(model_path))

    tabs = st.tabs([
        "1. Thẩm định 1 hồ sơ",
        "2. Chấm điểm hàng loạt (CSV)",
        "3. So sánh 5 mô hình & Ngưỡng cắt",
        "4. SHAP toàn cục & Kiểm chứng Scorecard",
    ])

    # ================= TAB 1: THẨM ĐỊNH 1 HỒ SƠ =================
    with tabs[0]:
        st.subheader("Chọn nhanh hồ sơ mẫu hoặc nhập thông tin khách hàng")
        preset = st.radio("Hồ sơ mẫu nhanh:", list(SAMPLE_PROFILES.keys()), horizontal=True)
        p = SAMPLE_PROFILES[preset]

        col_form, col_res = st.columns([1.05, 1.35], gap="large")
        with col_form:
            with st.form("single_form"):
                c1, c2 = st.columns(2)
                with c1:
                    age = st.number_input("Tuổi", 18, 100, int(p["age"]))
                    income = st.number_input("Thu nhập năm ($)", 1000.0, 1_000_000.0, float(p["income"]), step=1000.0)
                    amount = st.number_input("Số tiền vay ($)", 500.0, 500_000.0, float(p["amount"]), step=500.0)
                    emp = st.number_input("Thâm niên làm việc (năm)", 0.0, 60.0, float(p["emp"]), step=1.0)
                    hist = st.number_input("Lịch sử tín dụng (năm)", 0, 100, int(p["hist"]))
                with c2:
                    rate = st.number_input("Lãi suất (%)", 1.0, 35.0, float(p["rate"]), step=0.5)
                    home = st.selectbox("Tình trạng nhà ở", CATEGORIES["person_home_ownership"],
                                        index=CATEGORIES["person_home_ownership"].index(p["home"]))
                    intent = st.selectbox("Mục đích vay", CATEGORIES["loan_intent"],
                                          index=CATEGORIES["loan_intent"].index(p["intent"]))
                    grade = st.selectbox("Hạng khoản vay", CATEGORIES["loan_grade"],
                                         index=CATEGORIES["loan_grade"].index(p["grade"]))
                    default = st.selectbox("Lịch sử từng vỡ nợ", CATEGORIES["cb_person_default_on_file"],
                                           index=CATEGORIES["cb_person_default_on_file"].index(p["default"]))
                submitted = st.form_submit_button("Chấm điểm & Giải thích SHAP", type="primary", use_container_width=True)

        row = {
            "person_age": age, "person_income": income, "person_emp_length": emp,
            "loan_amnt": amount, "loan_int_rate": rate,
            "loan_percent_income": round(amount / max(income, 1.0), 4),
            "cb_person_cred_hist_length": hist, "person_home_ownership": home,
            "loan_intent": intent, "loan_grade": grade, "cb_person_default_on_file": default,
        }
        try:
            df_row = prepare_inputs(pd.DataFrame([row]), config)
            pd_raw, pd_cal, scores = predict_full(pipe, df_row, config, calibrator=calibrator)
            score_val = int(scores[0])
            grade_info = assign_risk_grade(score_val)
            exp = explain_single(pipe, explainer, df_row, top_k=3)

            with col_res:
                st.plotly_chart(plot_credit_score_gauge(score_val, grade_info), use_container_width=True)
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Điểm tín dụng", f"{score_val} / 850")
                k2.metric("PD (Hiệu chuẩn)", f"{pd_cal[0]:.2%}")
                k3.metric("PD (Gốc SMOTE)", f"{pd_raw[0]:.2%}")
                k4.metric("Hạng rủi ro", f"Hạng {grade_info['grade']}")

                rec_text = f"**Khuyến nghị ({grade_info['label']}):** {grade_info['decision']}"
                if grade_info["grade"] in ("A", "B"):
                    st.success(f"✅ {rec_text}")
                elif grade_info["grade"] in ("C", "D"):
                    st.warning(f"⚠️ {rec_text}")
                else:
                    st.error(f"🚫 {rec_text}")

                st.markdown("**Lý do giải trình chính (Reason Codes):**")
                for reason in exp["reason_codes_vi"]:
                    st.write(reason)

            st.plotly_chart(plot_local_shap_bar(exp, top_n=10), use_container_width=True)

            # Mô phỏng What-If
            with st.expander("Mô phỏng What-If: Điều chỉnh Thu nhập hoặc Số tiền vay để xem điểm thay đổi"):
                wc1, wc2 = st.columns(2)
                new_income = wc1.slider("Thử thay đổi Thu nhập năm ($)", 10000.0, 250000.0, float(income), step=2000.0)
                new_amount = wc2.slider("Thử thay đổi Số tiền vay ($)", 1000.0, 50000.0, float(min(amount, 50000.0)), step=500.0)
                row_sim = dict(row, person_income=new_income, loan_amnt=new_amount,
                               loan_percent_income=round(new_amount / new_income, 4))
                _, pd_sim, sc_sim = predict_full(pipe, prepare_inputs(pd.DataFrame([row_sim]), config), config, calibrator=calibrator)
                g_sim = assign_risk_grade(int(sc_sim[0]))
                st.info(
                    f"Kết quả mô phỏng: **Điểm = {int(sc_sim[0])}** (thay đổi {int(sc_sim[0]) - score_val:+d} điểm) "
                    f"| **PD = {pd_sim[0]:.2%}** | **Hạng {g_sim['grade']} — {g_sim['decision']}**"
                )
        except (ValueError, TypeError) as exc:
            with col_res:
                st.error(str(exc))

    # ================= TAB 2: CHẤM ĐIỂM HÀNG LOẠT =================
    with tabs[1]:
        st.subheader("Tải lên file CSV danh sách hồ sơ vay")
        uploaded = st.file_uploader("Chọn file CSV (11 cột đầu vào)", type=["csv"])
        if uploaded is not None:
            frame = pd.read_csv(uploaded)
            inputs = prepare_inputs(frame, config)
            _, pd_cal_b, scores_b = predict_full(pipe, inputs, config, calibrator=calibrator)
            out = inputs.copy()
            out["pd_calibrated"] = np.round(pd_cal_b, 4)
            out["credit_score"] = scores_b
            out["grade"] = [assign_risk_grade(s)["grade"] for s in scores_b]
            out["decision"] = [assign_risk_grade(s)["decision"] for s in scores_b]

            c_chart, c_tbl = st.columns([1, 1.6])
            with c_chart:
                cnt = out["grade"].value_counts().reindex(["A", "B", "C", "D", "E"], fill_value=0).reset_index()
                cnt.columns = ["Hạng", "Số hồ sơ"]
                st.plotly_chart(px.bar(cnt, x="Hạng", y="Số hồ sơ", title="Phân bố hồ sơ theo Hạng A → E"), use_container_width=True)
            with c_tbl:
                st.dataframe(out.head(100), hide_index=True, use_container_width=True)
            st.download_button("Tải kết quả CSV", out.to_csv(index=False).encode("utf-8-sig"),
                               "credit_scoring_batch_results.csv", "text/csv")

    # ================= TAB 3: SO SÁNH 5 MÔ HÌNH & NGƯỠNG CẮT =================
    with tabs[2]:
        cmp_path = PROJECT_ROOT / "reports" / "model_comparison.csv"
        if cmp_path.exists():
            st.subheader("Bảng xếp hạng 5 mô hình trên tập Test")
            st.dataframe(pd.read_csv(cmp_path), hide_index=True, use_container_width=True)

        c_roc, c_th = st.columns(2)
        roc_img = PROJECT_ROOT / "reports" / "figures" / "all_models_roc.png"
        if roc_img.exists():
            c_roc.image(str(roc_img), caption="Đường cong ROC của 5 mô hình")

        lgbm_csv = PROJECT_ROOT / "reports" / "results" / "lightgbm_test_proba.csv"
        if lgbm_csv.exists():
            with c_th:
                st.markdown("**Điều chỉnh Ngưỡng quyết định (Threshold Slider — LightGBM)**")
                th = st.slider("Ngưỡng cắt (Threshold)", 0.10, 0.90, 0.50, 0.02)
                df_l = pd.read_csv(lgbm_csv)
                y_pred = (df_l["y_proba"] >= th).astype(int)
                m1, m2, m3 = st.columns(3)
                m1.metric("Precision", f"{precision_score(df_l['y_true'], y_pred):.4f}")
                m2.metric("Recall (Bắt nợ xấu)", f"{recall_score(df_l['y_true'], y_pred):.4f}")
                m3.metric("F1-Score", f"{f1_score(df_l['y_true'], y_pred):.4f}")
                cm = confusion_matrix(df_l["y_true"], y_pred)
                st.dataframe(pd.DataFrame(cm, index=["Thực tế: Tốt (0)", "Thực tế: Xấu (1)"],
                                          columns=["Dự đoán: Tốt (0)", "Dự đoán: Xấu (1)"]), use_container_width=True)

    # ================= TAB 4: SHAP TOÀN CỤC & SCORECARD =================
    with tabs[3]:
        sc_csv = PROJECT_ROOT / "reports" / "results" / "scorecard_validation.csv"
        if sc_csv.exists():
            st.subheader("Kiểm chứng Thang điểm Tín dụng (Tỷ lệ nợ xấu thực tế Hạng A → E)")
            st.dataframe(pd.read_csv(sc_csv), hide_index=True, use_container_width=True)

        figs = PROJECT_ROOT / "reports" / "figures"
        r1c1, r1c2 = st.columns(2)
        if (figs / "shap_beeswarm.png").exists():
            r1c1.image(str(figs / "shap_beeswarm.png"), caption="SHAP Summary (Beeswarm)")
        if (figs / "shap_importance.png").exists():
            r1c2.image(str(figs / "shap_importance.png"), caption="SHAP Feature Importance")

        r2c1, r2c2 = st.columns(2)
        if (figs / "calibration_curve.png").exists():
            r2c1.image(str(figs / "calibration_curve.png"), caption="Calibration Curve (Trước vs. Sau hiệu chuẩn)")
        if (figs / "score_distribution.png").exists():
            r2c2.image(str(figs / "score_distribution.png"), caption="Phân phối Điểm tín dụng Tốt vs. Nợ xấu")


if __name__ == "__main__":
    main()