LUẬT CHUNG CỦA NHÓM (bắt buộc tuân thủ để kết quả 5 mô hình so sánh được với nhau)

1. DỮ LIỆU
- Chỉ lấy dữ liệu bằng: X_train, X_test, y_train, y_test = load_and_split_data(config)
- KHÔNG tự chia train/test, KHÔNG đổi random_state (=42), test_size (=0.2).
- KHÔNG sửa data/raw, config.yaml, src/data/*. Cần sửa thì báo nhóm trưởng.

2. PIPELINE
- Dùng: pipe = build_full_pipeline(config, model)
- SMOTE nằm sẵn trong pipeline, TUYỆT ĐỐI không tự áp SMOTE ngoài pipeline hoặc trước khi chia tập.
- Nếu muốn thử class_weight thay cho SMOTE: build_full_pipeline(config, model, balancing_method="none"). Không bật cả hai cùng lúc.

3. TINH CHỈNH & ĐÁNH GIÁ
- Tinh chỉnh tham số bằng StratifiedKFold(n_splits=5, shuffle=True, random_state=42) trên TẬP TRAIN, scoring="roc_auc".
- Tập TEST chỉ dùng 1 LẦN duy nhất sau khi đã chốt tham số, để báo cáo kết quả.
- Báo cáo đủ 5 chỉ số trên test: ROC-AUC, Gini (=2*AUC-1), F1, Recall (lớp nợ xấu = 1, ngưỡng 0.5), thêm AUC trên train để kiểm tra overfit. Không báo cáo Accuracy làm chỉ số chính.

4. CẤU TRÚC FILE (mỗi người 1 file riêng, theo đúng tên)
- src/modeling/model_lr.py        (Logistic Regression)
- src/modeling/model_dt.py        (Decision Tree)
- src/modeling/model_rf.py        (Random Forest)
- src/modeling/model_xgb.py       (XGBoost)
- src/modeling/model_lgbm.py      (LightGBM)
Mỗi file bắt buộc có 3 hàm cùng tên:
- get_model(config)        -> trả về estimator chưa fit
- get_param_space()        -> dict tham số, tiền tố "model__"
- tune(config, X_train, y_train, n_iter=40) -> trả về đối tượng search đã fit (RandomizedSearchCV hoặc tương đương)

5. ĐẦU RA PHẢI NỘP (tên model dùng: logistic_regression, decision_tree, random_forest, xgboost, lightgbm)
- models/<tên_model>.joblib: pipeline tốt nhất đã fit
- reports/results/<tên_model>.json với các khóa:
  {"model": ..., "best_params": {...}, "cv_auc": ..., "train_auc": ..., "test_auc": ..., "gini": ..., "f1": ..., "recall": ..., "threshold": 0.5}
- reports/results/<tên_model>_test_proba.csv: 2 cột y_true, y_proba trên tập test (để làm evaluator, calibration, scorecard)
- reports/figures/<tên_model>_*.png: tối thiểu ROC curve và confusion matrix
- 1 đoạn nhận xét 5-10 dòng: model mạnh/yếu ở đâu, có overfit không, đặc trưng quan trọng nhất.

6. GIT
- Mỗi người 1 nhánh: feature/<tên_model>. Chỉ thêm/sửa file của mình, không sửa file chung.
- Không đẩy file .joblib và data/processed/*.csv lên git (đã có trong .gitignore); gửi file model qua Drive/nhóm nếu cần.
- Commit nhỏ, rõ ràng. Tạo Pull Request, nhóm trưởng merge.
- Đồng bộ trước khi làm: git pull origin main.

7. CODE
- Dùng random_state=config["project"]["random_state"] cho mọi thứ có tính ngẫu nhiên.
- Dùng đường dẫn tương đối / PROJECT_ROOT, không dùng đường dẫn cứng kiểu D:\...
- Chạy được từ thư mục gốc dự án. Trước khi gửi PR chạy: python -m pytest -v

8. PHÂN CÔNG & HẠN
- Người 1: Logistic Regression + evaluator.py
- Người 2: Decision Tree + calibration.py
- Người 3: Random Forest + scorecard.py
- Người 4: XGBoost + explainability.py (SHAP)
- Người 5: LightGBM + train.py, app Streamlit, báo cáo
- Hạn nộp model riêng: [ngày ...]
- Hạn ghép toàn hệ thống + giao diện: [ngày ...]
- Hạn hoàn thiện báo cáo: [ngày ...]

9. CÁC LỖI CẤM
- Áp SMOTE trước khi chia tập (rò rỉ dữ liệu).
- Tinh chỉnh tham số bằng tập test.
- Mỗi người chia train/test khác nhau.
- Tự ý đổi config.yaml hoặc preprocessing.py mà không báo nhóm.