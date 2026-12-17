"""Tests for problem2.py.   Run:  python -m pytest test_problem2.py -v"""

import numpy as np
import pytest

from problem2 import (DEFAULT_DATA, DBSCANClassifier, KMeansClassifier, SoftmaxRegression,
                      evaluate, load_data, majority_label_map, pca_reduce, split_data)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@pytest.fixture(scope="module")
def data():
    X, y, feats, classes = load_data(DEFAULT_DATA)
    return X, y, feats, classes, split_data(X, y)


# ---------------- data / split ----------------
def test_dataset_shape(data):
    X, y, feats, classes, _ = data
    assert X.shape == (1000, 57)                      # 57 features after dropping filename/length
    assert "filename" not in feats and "length" not in feats and "label" not in feats
    assert len(classes) == 10
    assert np.all(np.bincount(y) == 100)              # 100 clips per genre


def test_split_sizes_and_stratification(data):
    *_, (Xtr, Xva, Xte, ytr, yva, yte) = data
    assert (len(ytr), len(yva), len(yte)) == (700, 150, 150)
    assert np.all(np.bincount(ytr) == 70)             # stratified: 70% of 100 per class
    assert np.all(np.bincount(yva) == 15)
    assert np.all(np.bincount(yte) == 15)


def test_split_is_disjoint_and_deterministic(data):
    # Check by ROW INDEX (GTZAN contains a few clips with identical feature rows,
    # so comparing feature values would wrongly flag those duplicates).
    X, y, *_ , (Xtr, *_ ) = data
    idx = np.arange(len(y)).reshape(-1, 1)
    itr, iva, ite, *_ = split_data(np.hstack([X, idx]), y)
    a, b, c = set(itr[:, -1]), set(iva[:, -1]), set(ite[:, -1])
    assert not (a & b) and not (a & c) and not (b & c) and len(a | b | c) == 1000
    Xtr2, *_ = split_data(X, y)                       # same seed -> same split
    assert np.array_equal(Xtr, Xtr2)


# ---------------- softmax ----------------
def test_softmax_rows_sum_to_one():
    z = np.array([[1000.0, 0.0, -1000.0], [1.0, 2.0, 3.0]])   # large values must not overflow
    p = SoftmaxRegression.softmax(z)
    assert np.allclose(p.sum(axis=1), 1.0) and np.all(np.isfinite(p))


def test_softmax_gradient_matches_numerical():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 4)), rng.integers(0, 3, 20)
    m = SoftmaxRegression(lam=0.1)
    m.W, m.b = rng.normal(size=(4, 3)), rng.normal(size=3)
    Y = np.eye(3)[y]
    _, dW, db = m.loss_and_grad(X, Y)
    eps = 1e-6
    for i, j in [(0, 0), (2, 1), (3, 2)]:
        m.W[i, j] += eps; lp, *_ = m.loss_and_grad(X, Y)
        m.W[i, j] -= 2 * eps; lm, *_ = m.loss_and_grad(X, Y)
        m.W[i, j] += eps
        assert abs((lp - lm) / (2 * eps) - dW[i, j]) < 1e-6
    m.b[1] += eps; lp, *_ = m.loss_and_grad(X, Y)
    m.b[1] -= 2 * eps; lm, *_ = m.loss_and_grad(X, Y)
    m.b[1] += eps
    assert abs((lp - lm) / (2 * eps) - db[1]) < 1e-6


def test_softmax_loss_decreases_and_matches_sklearn(data):
    *_, (Xtr, Xva, Xte, ytr, yva, yte) = data
    s = StandardScaler().fit(Xtr)
    m = SoftmaxRegression(lr=0.1, lam=1e-3, epochs=2000).fit(s.transform(Xtr), ytr, 10)
    assert m.loss_history[-1] < m.loss_history[0] / 3
    ours = (m.predict(s.transform(Xte)) == yte).mean()
    ref = (LogisticRegression(max_iter=5000).fit(s.transform(Xtr), ytr).predict(s.transform(Xte)) == yte).mean()
    assert ours > 0.6 and abs(ours - ref) < 0.08       # our implementation is close to sklearn's


# ---------------- clustering ----------------
def test_majority_label_map_ignores_noise():
    clusters = np.array([0, 0, 0, 1, 1, -1, -1, -1])
    labels = np.array([2, 2, 5, 7, 7, 9, 9, 9])
    assert majority_label_map(clusters, labels) == {0: 2, 1: 7}


def test_kmeans_classifier_on_separable_blobs():
    rng = np.random.default_rng(1)
    centers = np.array([[0, 0], [10, 10], [-10, 10]])
    Z = np.vstack([c + rng.normal(scale=0.5, size=(30, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 30)
    clf = KMeansClassifier(3).fit(Z, y)
    assert (clf.predict(Z) == y).all()
    assert list(clf.predict(np.array([[9.5, 9.8], [-9, 11]]))) == [1, 2]


def test_dbscan_classifier_uses_nearest_core_point():
    rng = np.random.default_rng(2)
    Z = np.vstack([rng.normal(scale=0.3, size=(30, 2)),
                   [10, 0] + rng.normal(scale=0.3, size=(30, 2)),
                   [[50, 50]]])                       # one isolated noise point
    y = np.array([4] * 30 + [6] * 30 + [1])
    clf = DBSCANClassifier(eps=1.0, min_samples=4).fit(Z, y)
    assert clf.n_clusters == 2 and set(clf.label_map.values()) == {4, 6}
    assert 1 not in clf.label_map.values()            # noise label is never used
    # a far-away query goes to the nearest core point's cluster, not to noise
    assert list(clf.predict(np.array([[0.2, 0.1], [9.0, 0.5], [40, 40]]))) == [4, 6, 6]


def test_pca_is_fit_on_training_only(data):
    *_, (Xtr, Xva, Xte, *_ ) = data
    s = StandardScaler().fit(Xtr)
    pca, Ztr, Zva, Zte = pca_reduce(s.transform(Xtr), s.transform(Xva), s.transform(Xte), 5)
    assert Ztr.shape == (700, 5) and Zva.shape == (150, 5) and Zte.shape == (150, 5)
    assert np.allclose(Ztr.mean(axis=0), 0, atol=1e-9)        # centred on train data
    assert not np.allclose(Zte.mean(axis=0), 0, atol=1e-9)    # test data was not used to fit


def test_evaluate_metrics():
    r = evaluate(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    assert r["accuracy"] == 0.75
    assert r["confusion_matrix"] == [[1, 1], [0, 2]]
    assert abs(r["precision"] - (1.0 + 2 / 3) / 2) < 1e-12
    assert abs(r["recall"] - (0.5 + 1.0) / 2) < 1e-12
