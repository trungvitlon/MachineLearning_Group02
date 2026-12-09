# LUẬT CHUNG & INTERFACE ĐỢT 2 (TÍCH HỢP CALIBRATION – SCORECARD – SHAP – STREAMLIT)

> Tài liệu này nối tiếp `evaluator.md` sau khi nhóm đã hoàn thành và so sánh 5 mô hình trên nhánh `v1`.
> **Bắt buộc tuân thủ đúng tên file, tên hàm và định dạng trả về** để Người 5 ghép vào giao diện Streamlit không bị lệch interface.

---

## 1. QUY ƯỚC CHUNG ĐỢT 2

- **Mô hình vô địch (Champion Model)**: Chốt dùng **`lightgbm`** (`test_auc = 0.9465`, `gini = 0.8930`, `f1 = 0.8363`, `recall = 0.7384`, ít overfit hơn XGBoost).
- **Nhánh gốc làm việc**: Tất cả tách nhánh từ **`v1`** và gửi Pull Request vào **`v1`** (CHƯA merge vào `main` cho tới khi test tổng thể xong).
  ```powershell
  git fetch origin
  git checkout -B v1 origin/v1
  git checkout -b feature/<ten_phan_viec>
  ```
- **Không sửa file chung** (`configs/config.yaml`, `src/data/*`, `data/raw/*`). Dùng `PROJECT_ROOT` từ `src.utils.config`, không dùng đường dẫn cứng kiểu `D:\...`.
- **Dữ liệu đầu vào sẵn có**:
  - Xác suất tập Test của LightGBM: `reports/results/lightgbm_test_proba.csv` (`y_true, y_proba`).
  - Tỷ lệ nợ xấu thực tế $\pi_{\text{real}}$: tính từ `y_train.mean()` qua `load_and_split_data(config)` (~`0.2182`).
  - File `models/lightgbm.joblib`: tải từ Drive chung của nhóm (hoặc chạy `python train.py --model lightgbm` nếu chưa có trên máy; không đẩy `.joblib` lên Git).
- **Trước khi tạo PR**: Chạy `python -m pytest -v` đảm bảo 100% pass.

---

## 2. LUỒNG KẾT NỐI GIỮA CÁC MODULE

```text
Hồ sơ đầu vào (DataFrame 11 cột)
        │
        ▼
models/lightgbm.joblib  ──► y_proba_raw (xác suất sau SMOTE)
        │
        ▼  [Người 2: src/modeling/calibration.py]
adjust_prior(y_proba_raw, pi_real)  ──► y_proba_cal (PD thực tế)
        │
        ▼  [Người 3: src/scoring/scorecard.py]
prob_to_score(y_proba_cal, config)  ──► score (300..850)
assign_risk_grade(score)            ──► grade (A..E), label, decision, color
        │
        ▼  [Người 4: src/scoring/explainability.py]
explain_single(pipeline, explainer, row_df) ──► shap_values + reason_codes_vi
        │
        ▼  [Người 5: app/main.py + app/components/charts.py]
Giao diện Streamlit 4 Tab (Gauge 300-850, Hạng A-E, SHAP Waterfall, What-If)
```

---

## 3. PHÂN CÔNG & INTERFACE BẮT BUỘC CHO TỪNG THÀNH VIÊN

### Người 1 — Threshold Tuning & Tích hợp nhánh `v1`
- **Nhánh**: `feature/evaluation-v2`
- **File chính**: `src/modeling/evaluator.py` *(bổ sung hàm mới, giữ nguyên các hàm cũ)*
- **Interface bắt buộc**:
  - `threshold_analysis(y_true, y_proba, thresholds=None) -> pd.DataFrame`
    - Trả về DataFrame gồm các cột: `threshold`, `precision`, `recall`, `f1`, `fpr` (mặc định quét từ `0.10` đến `0.90`, bước `0.05`).
  - `find_best_threshold(y_true, y_proba, metric: str = "f1", min_recall: float | None = None) -> dict`
    - Trả về: `{"threshold": float, "precision": float, "recall": float, "f1": float}`.
  - `plot_threshold_tuning(y_true, y_proba, model_name: str = "lightgbm") -> Path`
    - Lưu đồ thị Precision / Recall / F1 theo ngưỡng tại `reports/figures/threshold_tuning.png`.
- **Nhiệm vụ phối hợp**: Review & merge PR của Người 2, 3, 4, 5 vào `v1`; dọn file thừa (`data/raw/credit_data_sample.csv`, gộp `requirements-lightgbm.txt` vào `requirements.txt`); chạy `python -m pytest -v`.

---

### Người 2 — Hiệu chuẩn Xác suất sau SMOTE (`calibration.py`)
- **Nhánh**: `feature/calibration`
- **File chính**: `src/modeling/calibration.py`
- **Interface bắt buộc**:
  - `adjust_prior(y_proba, pi_real: float, pi_train: float = 0.5) -> np.ndarray`
    - Hiệu chỉnh xác suất theo công thức Bayes để loại bỏ độ lệch do SMOTE:
      $$\text{odds}_{\text{real}} = \frac{p}{1-p} \times \frac{\pi_{\text{real}}/(1-\pi_{\text{real}})}{\pi_{\text{train}}/(1-\pi_{\text{train}})}, \quad p_{\text{cal}} = \frac{\text{odds}_{\text{real}}}{1 + \text{odds}_{\text{real}}}$$
    - Nhớ `np.clip(y_proba, 1e-6, 1 - 1e-6)` để tránh chia cho 0.
  - `evaluate_calibration(y_true, y_proba_raw, y_proba_cal) -> dict`
    - Trả về dict: `{"brier_raw": ..., "brier_cal": ..., "mean_pred_raw": ..., "mean_pred_cal": ..., "actual_rate": ...}`.
  - `plot_calibration_curve(y_true, y_proba_raw, y_proba_cal, model_name: str = "lightgbm") -> Path`
    - Vẽ Reliability Diagram so sánh trước & sau hiệu chuẩn, lưu tại `reports/figures/calibration_curve.png`.
- **Đầu ra phải nộp**:
  - `src/modeling/calibration.py` (chạy được bằng `python -m src.modeling.calibration`)
  - `tests/test_calibration.py` (kiểm tra `brier_cal < brier_raw`, đầu ra nằm trong `(0, 1)`)
  - `reports/results/calibration_summary.json`
  - `reports/figures/calibration_curve.png`

---

### Người 3 — Quy đổi Điểm Tín dụng & Phân hạng Rủi ro (`scorecard.py`)
- **Nhánh**: `feature/scorecard`
- **File chính**: `src/scoring/scorecard.py`
- **Interface bắt buộc**:
  - `prob_to_score(pd_calibrated, config: dict | None = None) -> np.ndarray`
    - Đọc tham số PDO từ `config["scorecard"]` (`base_score=600`, `base_odds=50`, `pdo=20`, `min_score=300`, `max_score=850`).
    - Công thức:
      $$\text{Factor} = \frac{\text{PDO}}{\ln(2)}, \quad \text{Offset} = \text{BaseScore} - \text{Factor}\cdot\ln(\text{BaseOdds}), \quad \text{Score} = \text{Offset} + \text{Factor}\cdot\ln\left(\frac{1-p}{p}\right)$$
    - Làm tròn nguyên và cắt biên trong `[300, 850]`.
  - `assign_risk_grade(score: int) -> dict`
    - Trả về đúng 4 khóa `{"grade", "label", "decision", "color"}` theo bảng chuẩn:
      - `750–850`: `grade="A"`, `label="Rất tốt"`, `decision="Duyệt tự động (ưu đãi)"`, `color="#16a34a"`
      - `670–749`: `grade="B"`, `label="Tốt"`, `decision="Duyệt chuẩn"`, `color="#22c55e"`
      - `580–669`: `grade="C"`, `label="Trung bình"`, `decision="Thẩm định bổ sung"`, `color="#eab308"`
      - `500–579`: `grade="D"`, `label="Rủi ro cao"`, `decision="Yêu cầu tài sản đảm bảo / Giảm hạn mức"`, `color="#f97316"`
      - `300–499`: `grade="E"`, `label="Rủi ro rất cao"`, `decision="Từ chối duyệt vay"`, `color="#dc2626"`
  - `validate_scorecard(y_true, scores) -> pd.DataFrame`
    - Thống kê theo từng hạng `A → E`: `grade`, `count`, `bad_count`, `bad_rate_pct` (kiểm tra tỷ lệ nợ xấu thực tế tăng đơn điệu từ A đến E).
  - `plot_score_distribution(y_true, scores) -> Path`
    - Vẽ phân phối điểm nhóm Tốt (`0`) vs Xấu (`1`) tại `reports/figures/score_distribution.png`.
- **Đầu ra phải nộp**:
  - `src/scoring/scorecard.py` (chạy được bằng `python -m src.scoring.scorecard`)
  - `tests/test_scorecard.py` (kiểm tra điểm luôn trong `[300, 850]` và giảm đơn điệu khi `pd` tăng)
  - `reports/results/scorecard_validation.csv`
  - `reports/figures/score_distribution.png`

---

### Người 4 — Giải thích Mô hình bằng SHAP (`explainability.py`)
- **Nhánh**: `feature/explainability`
- **File chính**: `src/scoring/explainability.py`
- **Interface bắt buộc**:
  - `create_explainer(pipeline)`
    - Trích `model = pipeline.named_steps["model"]` và trả về `shap.TreeExplainer(model)`.
  - `transform_for_shap(pipeline, X_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]`
    - Chạy qua `features` + `preprocessor` trong `pipeline` để trả về `(X_transformed, feature_names)`.
  - `explain_single(pipeline, explainer, row_df: pd.DataFrame, top_k: int = 3) -> dict`
    - Trả về dict gồm:
      ```python
      {
          "base_value": float,
          "shap_values": np.ndarray,           # 1D array cùng độ dài feature_names
          "feature_names": list[str],
          "top_risk_factors": list[dict],      # [{"feature": ..., "shap_value": ...}, ...] (SHAP > 0)
          "top_protective_factors": list[dict],# [{"feature": ..., "shap_value": ...}, ...] (SHAP < 0)
          "reason_codes_vi": list[str],        # Câu giải thích tiếng Việt dễ hiểu cho nhân viên tín dụng
      }
      ```
  - `explain_global(pipeline, X_sample: pd.DataFrame, max_display: int = 15) -> tuple[Path, Path]`
    - Lưu `reports/figures/shap_beeswarm.png` và `reports/figures/shap_importance.png`.
- **Đầu ra phải nộp**:
  - `src/scoring/explainability.py`
  - `tests/test_explainability.py`
  - `notebooks/03_shap_and_scorecard.ipynb`
  - `reports/figures/shap_beeswarm.png`, `shap_importance.png`, `shap_waterfall_sample.png`

---

### Người 5 — Nâng cấp Giao diện Streamlit & Hoàn thiện Báo cáo
- **Nhánh**: `feature/app-v2` *(tách từ `v1` sau khi Chặng 1 merge, hoặc làm song song bằng mock dữ liệu trước)*
- **File chính**: `app/main.py`, `app/components/charts.py`, `reports/project_report.md`
- **Yêu cầu giao diện (`app/main.py`) — 4 Tab trực quan**:
  1. **Tab 1 — Thẩm định 1 hồ sơ**:
     - Giữ form nhập 11 cột + thêm **3 nút chọn nhanh hồ sơ mẫu** (*Tốt / Trung bình / Rủi ro cao*).
     - Gọi trọn chuỗi: `LightGBM → adjust_prior → prob_to_score + assign_risk_grade → explain_single`.
     - Hiển thị **Đồng hồ Điểm tín dụng Plotly Gauge (`300–850`)**, 4 thẻ KPI (`Điểm`, `PD hiệu chuẩn`, `Hạng A–E`, `Quyết định`), **Biểu đồ SHAP cục bộ** + danh sách **Reason Codes tiếng Việt**.
     - Thêm thanh trượt **Mô phỏng What-If** (chỉnh thử `person_income` hoặc `loan_amnt` để xem điểm đổi theo thời gian thực).
  2. **Tab 2 — Chấm điểm hàng loạt CSV**:
     - Bổ sung các cột `pd_calibrated`, `credit_score`, `grade`, `decision` vào bảng kết quả & file tải về + biểu đồ cột phân bố hạng `A–E`.
  3. **Tab 3 — So sánh 5 mô hình & Ngưỡng cắt**:
     - Hiển thị bảng `model_comparison.csv`, đồ thị ROC 5 mô hình, và **Thanh trượt Threshold (`0.1 → 0.9`)** cập nhật trực tiếp Confusion Matrix, Recall, F1.
  4. **Tab 4 — Giải thích SHAP toàn cục & Kiểm chứng Scorecard**:
     - Hiển thị `shap_beeswarm.png`, `shap_importance.png`, `calibration_curve.png`, `score_distribution.png` và bảng `scorecard_validation.csv`.
- **Báo cáo cuối**: Cập nhật đầy đủ số liệu 5 mô hình, Calibration, Scorecard A–E và SHAP vào `reports/project_report.md`.

---

## 4. LỊCH TRÌNH GHÉP HỆ THỐNG

1. **Chặng 1 (Song song — Người 1, 2, 3, 4)**: Hoàn thành 4 module + unit tests → mở PR vào `v1`.
2. **Chặng 2 (Tích hợp — Người 5 + Người 1)**: Kéo `v1`, tích hợp 3 module vào `app/main.py`, chạy test thực tế với `models/lightgbm.joblib`.
3. **Chặng 3 (Chốt dự án)**: Chạy `python -m pytest -v` pass 100% trên `v1` → tạo **1 Pull Request duy nhất `v1 → main`** để chốt bản nộp chính thức.
