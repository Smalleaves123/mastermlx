"""Semantic ML regression checks, independent of backend agreement alone."""

import numpy as np
import pytest

from mastermlx import get_backend, set_backend
from mastermlx.clustering import KMeans
from mastermlx.ensemble import HistGradientBoostingClassifier
from mastermlx.ensemble.hist_gb import _HistTree
from mastermlx.trees import DecisionTreeClassifier, RandomForestClassifier


@pytest.fixture(params=["numpy", "cython", "cpp", "auto"])
def backend(request):
    if request.param == "cython":
        pytest.importorskip("mastermlx.accel._tree_ops")
    if request.param == "cpp":
        pytest.importorskip("mastermlx.ensemble._hist_cpp")
    previous = get_backend()
    set_backend(request.param)
    try:
        yield request.param
    finally:
        set_backend(previous)


def test_histgb_leaf_sample_count_is_not_hessian_sum(backend):
    X = np.array([[0.0]] * 4 + [[1.0]] * 4)
    y = np.array([0] * 4 + [1] * 4)
    model = HistGradientBoostingClassifier(
        n_estimators=1, learning_rate=1.0, max_depth=1, min_samples_leaf=2,
    ).fit(X, y)

    # Each leaf has four samples but Hessian sum 1. Newton updates are -2/+2.
    if backend == "cpp":
        assert model.trees_[0]._compiled
    np.testing.assert_array_equal(model.predict(X), y)
    np.testing.assert_allclose(model.predict_raw(X), [-2.0] * 4 + [2.0] * 4)


@pytest.mark.parametrize("hessian", [0.25, 100.0])
def test_hist_tree_rejects_undersized_leaves_even_with_large_hessian(backend, hessian):
    tree = _HistTree(max_depth=1, min_samples_leaf=2).fit(
        np.array([[0], [1], [1], [1]], dtype=np.int32),
        np.array([-3.0, 1.0, 1.0, 1.0]),
        np.full(4, hessian),
    )
    assert tree.split_features().size == 0
    np.testing.assert_array_equal(tree.predict(np.array([[0], [1]])), [0.0, 0.0])


def test_hist_tree_rejects_numerically_empty_hessian_children(backend):
    tree = _HistTree(max_depth=1, min_samples_leaf=2).fit(
        np.array([[0], [0], [1], [1]], dtype=np.int32),
        np.array([-1.0, -1.0, 1.0, 1.0]),
        np.array([1e-20, 1e-20, 1.0, 1.0]),
    )
    assert tree.split_features().size == 0
    assert np.all(np.isfinite(tree.predict(np.array([[0], [1]]))))


@pytest.mark.parametrize("labels", [
    np.array(["cat", "cat", "dog", "dog"]),
    np.array([0.1, 0.1, 0.9, 0.9]),
    np.array([2 ** 63 + 1, 2 ** 63 + 1, 2 ** 63 + 2, 2 ** 63 + 2], dtype=np.uint64),
    np.array([-100, -100, 42, 42]),
])
def test_tree_preserves_class_labels_without_lossy_integer_casts(backend, labels):
    X = np.arange(4.0).reshape(-1, 1)
    model = DecisionTreeClassifier(max_depth=1).fit(X, labels)
    prediction = model.predict(X)
    np.testing.assert_array_equal(prediction, labels)
    assert prediction.dtype == labels.dtype
    np.testing.assert_array_equal(model.classes_, np.unique(labels))
    # Leaf values remain original labels, preserving the serialized tree layout.
    assert model.root_.left.value == labels[0]
    assert model.root_.right.value == labels[-1]


def test_tree_supports_multiclass_strings_and_refitting(backend):
    X = np.arange(6.0).reshape(-1, 1)
    y = np.array(["a", "a", "b", "b", "c", "c"])
    model = DecisionTreeClassifier(max_depth=2).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    model.fit(X, np.array(["only"] * 6))
    np.testing.assert_array_equal(model.predict(X), ["only"] * 6)
    np.testing.assert_array_equal(model.classes_, ["only"])


def test_random_forest_inherits_string_label_support(backend):
    X = np.arange(6.0).reshape(-1, 1)
    y = np.array(["cat"] * 3 + ["dog"] * 3)
    model = RandomForestClassifier(n_estimators=3, bootstrap=False, random_state=0).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize("init", ["kmeans++", "random"])
def test_kmeans_handles_identical_rows_without_nan_probabilities(backend, init):
    X = np.ones((6, 2))
    with np.errstate(divide="raise", invalid="raise"):
        model = KMeans(n_clusters=3, init=init, n_init=2, random_state=0).fit(X)
    assert model.inertia_ == 0.0
    assert 1 <= model.n_iter_ <= model.max_iter
    np.testing.assert_array_equal(model.cluster_centers_, np.ones((3, 2)))
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    np.testing.assert_array_equal(model.transform(X), np.zeros((6, 3)))


def test_kmeans_supports_more_centers_than_unique_rows_reproducibly(backend):
    X = np.array([[0.0, 0.0]] * 4 + [[2.0, 2.0]] * 4)
    with np.errstate(divide="raise", invalid="raise"):
        first = KMeans(n_clusters=4, n_init=2, random_state=7).fit(X)
        second = KMeans(n_clusters=4, n_init=2, random_state=7).fit(X)
    assert first.inertia_ == 0.0
    assert np.all(np.isfinite(first.cluster_centers_))
    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)
    np.testing.assert_array_equal(first.predict(X), first.labels_)


def test_histgb_semantics_match_sklearn_on_a_separable_stump(backend):
    reference_module = pytest.importorskip("sklearn.ensemble")
    X = np.array([[0.0]] * 4 + [[1.0]] * 4)
    y = np.array([0] * 4 + [1] * 4)
    model = HistGradientBoostingClassifier(
        n_estimators=1, learning_rate=1.0, max_depth=1, min_samples_leaf=2,
    ).fit(X, y)
    reference = reference_module.HistGradientBoostingClassifier(
        max_iter=1, learning_rate=1.0, max_depth=1, min_samples_leaf=2,
        early_stopping=False, random_state=0,
    ).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), reference.predict_proba(X), atol=1e-12)
