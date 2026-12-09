import joblib
import pytest
from src.data.loader import load_and_split_data
from src.scoring.explainability import create_explainer, explain_single
from src.utils.config import PROJECT_ROOT, load_config


def test_explain_single_returns_valid_structure():
    model_path = PROJECT_ROOT / "models" / "lightgbm.joblib"
    if not model_path.exists():
        pytest.skip("Chưa có models/lightgbm.joblib trên máy")

    config = load_config()
    _, X_test, _, _ = load_and_split_data(config)
    pipe = joblib.load(model_path)

    explainer = create_explainer(pipe)
    res = explain_single(pipe, explainer, X_test.iloc[[0]], top_k=3)

    assert set(res.keys()) == {
        "base_value", "shap_values", "feature_names",
        "top_risk_factors", "top_protective_factors", "reason_codes_vi",
    }
    assert len(res["shap_values"]) == len(res["feature_names"])
    assert len(res["reason_codes_vi"]) > 0