import numpy as np

from cassava.metrics import evaluate_predictions

NAMES = ["cbb", "cbsd", "cgm", "cmd", "healthy"]


def test_majority_classifier_has_high_accuracy_but_low_macro_f1():
    # the reason the proposal uses macro F1 (Gap 1)
    y = np.array([3] * 80 + [0] * 5 + [1] * 5 + [2] * 5 + [4] * 5)
    pred = np.full_like(y, 3)
    m = evaluate_predictions(y, pred, NAMES)
    assert m["accuracy"] == 0.8
    assert m["macro_f1"] < 0.2
    assert m["per_class"]["cbb"]["f1"] == 0.0


def test_perfect_predictions():
    y = np.arange(5).repeat(3)
    m = evaluate_predictions(y, y, NAMES)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert np.array_equal(np.array(m["confusion_matrix"]), np.eye(5) * 3)
