import numpy as np
from src.scoring.scorecard import assign_risk_grade, prob_to_score, validate_scorecard
from src.utils.config import load_config


def test_prob_to_score_bounds_and_monotonicity():
    config = load_config()
    probs = np.array([0.001, 0.02, 0.10, 0.30, 0.70, 0.99])
    scores = prob_to_score(probs, config=config)

    # Điểm luôn nằm trong [300, 850]
    assert (scores >= 300).all() and (scores <= 850).all()
    # Xác suất nợ xấu tăng -> Điểm tín dụng phải giảm đơn điệu
    assert np.all(np.diff(scores) <= 0)


def test_assign_risk_grade_mapping():
    assert assign_risk_grade(800)["grade"] == "A"
    assert assign_risk_grade(700)["grade"] == "B"
    assert assign_risk_grade(620)["grade"] == "C"
    assert assign_risk_grade(540)["grade"] == "D"
    assert assign_risk_grade(420)["grade"] == "E"


def test_validate_scorecard_structure():
    y_true = np.array([0, 0, 0, 1, 1])
    scores = np.array([780, 700, 610, 520, 400])
    df = validate_scorecard(y_true, scores)
    assert list(df.columns) == ["grade", "count", "bad_count", "bad_rate_pct"]
    assert df["count"].sum() == 5