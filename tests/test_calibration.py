import numpy as np
from src.modeling.calibration import adjust_prior, evaluate_calibration


def test_adjust_prior_lowers_smote_probabilities():
    p_raw = np.array([0.1, 0.5, 0.8, 0.95])
    p_cal = adjust_prior(p_raw, pi_real=0.2182, pi_train=0.5)

    assert p_cal.shape == p_raw.shape
    assert (p_cal > 0.0).all() and (p_cal < 1.0).all()
    # Khi pi_real < pi_train, xác suất sau hiệu chuẩn phải nhỏ hơn xác suất thô SMOTE
    assert (p_cal < p_raw).all()
    # Tại p_raw = 0.5 (odds=1), p_cal phải xấp xỉ đúng pi_real
    assert abs(p_cal[1] - 0.2182) < 1e-4


def test_evaluate_calibration_keys():
    y_true = np.array([0, 0, 0, 0, 1])
    p_raw = np.array([0.2, 0.3, 0.4, 0.5, 0.8])
    p_cal = adjust_prior(p_raw, pi_real=0.2, pi_train=0.5)
    res = evaluate_calibration(y_true, p_raw, p_cal)

    assert set(res.keys()) == {"brier_raw", "brier_cal", "mean_pred_raw", "mean_pred_cal", "actual_rate"}
    assert res["brier_cal"] < res["brier_raw"]