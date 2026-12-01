import numpy as np
import polars as pl
import pytest
from sklearn.tree import DecisionTreeClassifier

from quantfalcon.feature_importance import mda, sfi


class FixedCV:
    def __init__(self, splits):
        self.splits = splits

    def split(self, X):
        return iter(self.splits)


def test_probability_mda_matches_book_normalization_and_sfi_score():
    X = pl.DataFrame({"signal": [0.2, 0.8] * 4, "neutral": [0.5] * 8})
    y = np.array([0, 1] * 4)
    train, test = np.arange(4), np.arange(4, 8)
    cv = FixedCV([(train, test)])
    w_train, w_test = np.array([1., 3., 2., 4.]), np.array([4., 3., 2., 1.])
    fitted = []

    class Model:
        classes_ = np.array([0, 1])

        def fit(self, X, y, sample_weight=None):
            fitted.append((X.shape[1], sample_weight))
            return self

        def predict_proba(self, X):
            return np.column_stack((1 - X[:, 0], X[:, 0]))

    def weights(train_rows, test_rows):
        np.testing.assert_array_equal(train_rows, train)
        np.testing.assert_array_equal(test_rows, test)
        return w_train, w_test

    seed = 4
    baseline, importance = mda(
        Model, X, y, cv, scoring="neg_log_loss", seed=seed, fold_sample_weight=weights, relative=True,
    )
    values = X["signal"].to_numpy()[test]
    permuted = values[np.random.default_rng(seed).permutation(test.size)]
    original_loss = -np.average(np.log(np.where(y[test] == 1, values, 1 - values)), weights=w_test)
    permuted_loss = -np.average(np.log(np.where(y[test] == 1, permuted, 1 - permuted)), weights=w_test)
    assert baseline == pytest.approx([-original_loss])
    assert importance["feature"].to_list() == ["signal", "neutral"]
    assert importance["mean"].to_list() == pytest.approx([(permuted_loss - original_loss) / permuted_loss, 0.0])
    assert importance["std"].is_nan().all()

    sfi_baseline, single = sfi(Model, X, y, cv, scoring="neg_log_loss", fold_sample_weight=weights)
    assert sfi_baseline == pytest.approx(baseline)
    assert single["mean"].to_list() == pytest.approx([-original_loss, np.log(0.5)])
    assert [width for width, _ in fitted] == [2, 2, 1, 1]
    for _, fit_weight in fitted:
        np.testing.assert_array_equal(fit_weight, w_train)


@pytest.mark.parametrize("method", [mda, sfi])
def test_probability_score_handles_a_class_absent_in_each_training_fold(method):
    X = pl.DataFrame({"a": [0.0, 0.0, 1.0, 1.0]})
    y = [0, 0, 1, 1]
    cv = FixedCV([([0, 1], [2, 3]), ([2, 3], [0, 1])])
    kwargs = {"relative": True} if method is mda else {}
    scores, importance = method(DecisionTreeClassifier, X, y, cv, scoring="neg_log_loss", **kwargs)
    missed = np.log(np.finfo(np.float64).eps)
    assert scores == pytest.approx([missed, missed])
    assert importance["mean"][0] == pytest.approx(0.0 if method is mda else missed)
    assert importance["std"][0] == pytest.approx(0.0)


def test_fold_weights_are_validated_without_replacing_row_weight_api():
    X = pl.DataFrame({"a": [0, 1, 0, 1]})
    y = [0, 1, 0, 1]
    cv = FixedCV([([0, 1], [2, 3])])
    with pytest.raises(ValueError, match="either sample_weight or fold_sample_weight"):
        sfi(DecisionTreeClassifier, X, y, cv, sample_weight=[1] * 4, fold_sample_weight=lambda *_: (None, None))
    with pytest.raises(ValueError, match="2 finite non-negative train weights"):
        mda(DecisionTreeClassifier, X, y, cv, fold_sample_weight=lambda *_: ([1.0], None))
