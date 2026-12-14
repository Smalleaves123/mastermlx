"""High-level tabular training workflows."""

from __future__ import annotations

from copy import copy, deepcopy

import numpy as np
from typing import Any

from ..base import BaseExperiment, BaseReport, BaseResult, ModelBundle
from ..data.contract import DataContract
from ..data.evaluation import EvaluationReport, _as_array, _resolve_cv
from ..data.inspection import (
    _score_estimator,
    partial_dependence as compute_partial_dependence,
    permutation_importance as compute_permutation_importance,
)
from ..data.search import GridSearchCV, RandomizedSearchCV
from ..data.cv import KFold
from ..data.drift import drift_report
from ..data.model_selection import _split_cv, cross_val_score
from ..data.quality import quality_report
from ..math_tools.calibration import brier_score, expected_calibration_error, maximum_calibration_error
from ..preprocessing import AutoPreprocessor, Pipeline as PreprocessingPipeline
from ..utils.estimator import clone
from ..utils.metrics import accuracy, mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error


def _normalize_steps(preprocessing):
    if preprocessing is None:
        return []
    if isinstance(preprocessing, str):
        if preprocessing != "auto":
            raise ValueError("preprocessing string must be 'auto'")
        return [("preprocess", AutoPreprocessor())]
    if isinstance(preprocessing, PreprocessingPipeline):
        return list(preprocessing.steps)
    if isinstance(preprocessing, (list, tuple)):
        if not preprocessing:
            raise ValueError("preprocessing steps must be non-empty")
        first = preprocessing[0]
        if isinstance(first, tuple) and len(first) == 2:
            return list(preprocessing)
        return [(f"preprocess_{idx}", step) for idx, step in enumerate(preprocessing)]
    if hasattr(preprocessing, "fit") and hasattr(preprocessing, "transform"):
        return [("preprocess", preprocessing)]
    raise TypeError("preprocessing must be None, a transformer, a pipeline, or a list of steps")


def _build_pipeline(model, preprocessing):
    steps = _normalize_steps(preprocessing)
    steps.append(("model", model))
    return PreprocessingPipeline(steps)


class TabularExperiment(BaseExperiment):
    """Business-friendly tabular workflow for preprocessing, search, and evaluation."""

    def __init__(
        self,
        model,
        preprocessing=None,
        search="grid",
        param_grid=None,
        param_distributions=None,
        n_iter=10,
        cv=None,
        scoring=None,
        refit=True,
        return_train_score=False,
        random_state=None,
        task="classification",
        data_contract=None,
    ):
        super().__init__()
        self.model = model
        self.preprocessing = preprocessing
        self.search = search
        self.param_grid = param_grid
        self.param_distributions = param_distributions
        self.n_iter = int(n_iter)
        self.cv = cv
        self.scoring = scoring
        self.refit = refit
        self.return_train_score = return_train_score
        self.random_state = random_state
        self.task = task
        self.data_contract = data_contract
        self.pipeline_ = None
        self.searcher_ = None
        self.best_estimator_: Any | None = None
        self.best_params_ = None
        self.best_score_ = None
        self.cv_results_ = None
        self.cv_scores_ = None
        self.reference_X_ = None
        self.reference_y_ = None
        self.reference_input_ = None
        self.permutation_importance_ = None
        self.partial_dependence_ = {}
        self.bundle_ = None

    def _resolve_searcher(self, pipeline):
        if self.search is None:
            return None
        if self.search == "grid":
            if self.param_grid is None:
                return None
            return GridSearchCV(
                pipeline,
                self.param_grid,
                cv=self.cv,
                scoring=self.scoring,
                refit=self.refit,
                return_train_score=self.return_train_score,
            )
        if self.search == "random":
            if self.param_distributions is None:
                raise ValueError("param_distributions must be provided when search='random'")
            return RandomizedSearchCV(
                pipeline,
                self.param_distributions,
                n_iter=self.n_iter,
                cv=self.cv,
                scoring=self.scoring,
                refit=self.refit,
                return_train_score=self.return_train_score,
                random_state=self.random_state,
            )
        raise ValueError("search must be one of: None, 'grid', 'random'")

    def fit(self, X, y, groups=None):
        if self.data_contract is not None:
            if not isinstance(self.data_contract, DataContract):
                raise TypeError("data_contract must be a DataContract")
            self.data_contract.fit(X, y)
        self.reference_input_ = deepcopy(X)
        X = np.asarray(X)
        y = np.asarray(y)
        self.reference_X_ = np.array(X, copy=True)
        self.reference_y_ = np.array(y, copy=True)
        pipeline = _build_pipeline(clone(self.model), self.preprocessing)
        self.pipeline_ = pipeline
        searcher = self._resolve_searcher(pipeline)
        if searcher is None:
            self.best_estimator_ = pipeline.fit(X, y)
            self.best_params_ = pipeline.get_params()
            self.best_score_ = None
            self.cv_results_ = None
            self.searcher_ = None
            return self

        if groups is not None:
            searcher.cv = _resolve_cv(self.cv, self.task, len(y), groups, self.random_state)
        self.searcher_ = searcher
        self.searcher_.fit(X, y, groups=groups)
        self.best_estimator_ = self.searcher_.best_estimator_
        self.best_params_ = self.searcher_.best_params_
        self.best_score_ = self.searcher_.best_score_
        self.cv_results_ = self.searcher_.cv_results_
        return self

    def _require_fitted(self):
        if self.best_estimator_ is None:
            raise RuntimeError("TabularExperiment has not been fit yet")
        return self.best_estimator_

    def _validate_input(self, X):
        if self.data_contract is not None:
            self.data_contract.check(X, raise_on_error=True)
        return X

    def predict(self, X):
        best = self._require_fitted()
        return best.predict(self._validate_input(X))

    def predict_proba(self, X):
        best = self._require_fitted()
        if not hasattr(best, "predict_proba"):
            raise AttributeError("Best estimator does not define predict_proba")
        return best.predict_proba(self._validate_input(X))

    def score(self, X, y):
        best = self._require_fitted()
        return best.score(self._validate_input(X), y)

    def cv_score(self, X, y, groups=None):
        """Refit the selected configuration in each fold, without repeating search.

        Use nested_cv_report to evaluate the search procedure itself.
        """

        pipe = self._require_fitted()
        self._validate_input(X)
        cv = self.cv
        if groups is not None:
            cv = _resolve_cv(cv, self.task, len(y), groups, self.random_state)
        if cv is None:
            n_splits = min(5, np.asarray(X).shape[0])
            if n_splits < 2:
                raise ValueError("at least two samples are required for cross-validation")
            cv = KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=0 if self.random_state is None else self.random_state,
            )
        scores = cross_val_score(pipe, X, y, cv=cv, scoring=self.scoring, groups=groups)
        self.cv_scores_ = np.asarray(scores, dtype=float)
        return self.cv_scores_

    def nested_cv_report(self, X, y, *, outer_cv=5, groups=None):
        """Run a fresh inner search per outer fold without changing this experiment.

        The configured cv controls inner splits. Integer split counts use
        GroupKFold when groups are supplied. Explicit splitters take precedence.
        """
        if not self.refit or self.search is None or (self.search == "grid" and self.param_grid is None):
            raise ValueError("nested evaluation requires a configured search with refit enabled")
        if isinstance(self.scoring, (list, tuple, dict)):
            raise ValueError("nested evaluation requires a single scoring metric")
        table = X
        X, y, groups = _as_array(X, y, groups)
        seed = 0 if self.random_state is None else self.random_state
        splitter = _resolve_cv(outer_cv, self.task, len(y), groups, seed)
        folds = []
        for train, test in _split_cv(splitter, X, y, groups):
            if np.intersect1d(np.arange(len(y))[train], np.arange(len(y))[test]).size:
                raise ValueError("outer training and test samples overlap")
            fold = copy(self)
            fold.data_contract = deepcopy(self.data_contract)
            fold.cv = deepcopy(self.cv)
            # Preserve column names for contracts on dataframe inputs.
            train_X = table.iloc[train] if hasattr(table, "iloc") else X[train]
            test_X = table.iloc[test] if hasattr(table, "iloc") else X[test]
            fold.fit(train_X, y[train], groups=None if groups is None else groups[train])
            score = _score_estimator(fold, test_X, y[test], self.scoring)
            folds.append({
                "train_size": len(y[train]),
                "test_size": len(y[test]),
                "best_params": fold.best_params_,
                "inner_score": fold.best_score_,
                "outer_score": score,
            })
        if not folds:
            raise ValueError("outer_cv produced no folds")
        scores = np.asarray([fold["outer_score"] for fold in folds])
        return BaseReport({
            "folds": folds,
            "scores": scores,
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std()),
        })

    def evaluation_report(
        self,
        X=None,
        y=None,
        *,
        cv=None,
        groups=None,
        n_bootstrap=1000,
        confidence_level=0.95,
        train_sizes=None,
        include_learning_curve=True,
    ):
        """Build an OOF, CV, uncertainty, and learning-curve report."""

        best = self._require_fitted()
        if X is None:
            X = self.reference_input_ if self.reference_input_ is not None else self.reference_X_
        if y is None and (X is self.reference_X_ or X is self.reference_input_):
            y = self.reference_y_
        if X is None or y is None:
            raise ValueError("X and y are required for an evaluation report")
        self._validate_input(X)
        evaluator = EvaluationReport(
            clone(best),
            task=self.task,
            scoring=self.scoring,
            random_state=self.random_state,
        )
        return evaluator.run(
            X,
            y,
            cv=self.cv if cv is None else cv,
            groups=groups,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            train_sizes=train_sizes,
            include_learning_curve=include_learning_curve,
        )

    def _feature_importance_report(self):
        pipeline = self._require_fitted()
        named_steps = pipeline.named_steps
        model = named_steps.get("model", pipeline)
        if hasattr(model, "feature_importances_"):
            values = np.asarray(model.feature_importances_, dtype=float).ravel()
            kind = "split_frequency"
        elif hasattr(model, "coef_"):
            coefficients = np.asarray(model.coef_, dtype=float)
            values = (
                np.abs(coefficients).mean(axis=0)
                if coefficients.ndim > 1
                else np.abs(coefficients).ravel()
            )
            kind = "absolute_coefficient"
        else:
            return None

        names = np.asarray([f"x{idx}" for idx in range(pipeline.n_features_in_ or values.size)], dtype=object)
        for name, step in list(named_steps.items())[:-1]:
            if not hasattr(step, "get_feature_names_out"):
                continue
            try:
                names = np.asarray(step.get_feature_names_out(names), dtype=object).ravel()
            except (TypeError, ValueError, RuntimeError):
                names = np.asarray(step.get_feature_names_out(), dtype=object).ravel()
        if names.size != values.size:
            names = np.asarray([f"feature_{idx}" for idx in range(values.size)], dtype=object)
        order = np.argsort(-values, kind="stable")
        return {
            "kind": kind,
            "items": [
                {"feature": str(names[index]), "importance": float(values[index])}
                for index in order
            ],
        }

    def permutation_importance(
        self,
        X=None,
        y=None,
        *,
        scoring=None,
        n_repeats=5,
        random_state=None,
    ):
        """Compute and retain model-agnostic feature importance."""

        best = self._require_fitted()
        if X is None:
            X = self.reference_input_ if self.reference_input_ is not None else self.reference_X_
        if y is None and (X is self.reference_X_ or X is self.reference_input_):
            y = self.reference_y_
        if X is None or y is None:
            raise ValueError("X and y are required for permutation importance")
        self._validate_input(X)
        self.permutation_importance_ = compute_permutation_importance(
            best,
            X,
            y,
            scoring=self.scoring if scoring is None else scoring,
            n_repeats=n_repeats,
            random_state=self.random_state if random_state is None else random_state,
        )
        return self.permutation_importance_

    def partial_dependence(self, feature, X=None, **kwargs):
        """Compute and retain a PDP/ICE report for one input feature."""

        best = self._require_fitted()
        if X is None:
            X = self.reference_input_ if self.reference_input_ is not None else self.reference_X_
        if X is None:
            raise ValueError("X is required for partial dependence")
        self._validate_input(X)
        result = compute_partial_dependence(best, X, feature, **kwargs)
        self.partial_dependence_[str(result["feature"])] = result
        return result

    def to_bundle(self, *, metadata=None):
        """Package the fitted best pipeline for validated local inference."""

        best = self._require_fitted()
        reference = self.reference_input_ if self.reference_input_ is not None else self.reference_X_
        if reference is None:
            raise RuntimeError("TabularExperiment has no reference schema")
        values = np.asarray(reference)
        columns = getattr(reference, "columns", None)
        feature_names = (
            [f"x{index}" for index in range(values.shape[1])]
            if columns is None
            else [str(name) for name in columns]
        )
        bundle_metadata = {} if metadata is None else dict(metadata)
        bundle_metadata.setdefault("task", self.task)
        self.bundle_ = ModelBundle.from_fitted(
            best,
            feature_names=feature_names,
            data_contract=self.data_contract,
            metadata=bundle_metadata,
        )
        return self.bundle_

    def report(
        self,
        X=None,
        y=None,
        *,
        drift_reference=None,
        n_bins=10,
        include_permutation_importance=False,
        permutation_repeats=5,
    ):
        """Build a compact quality, drift, performance, and calibration report.

        With no arguments, the report describes the training reference data.
        Passing new ``X`` compares it against that reference for drift.
        """

        self._require_fitted()
        if X is None:
            X = self.reference_input_ if self.reference_input_ is not None else self.reference_X_
        if y is None and (X is self.reference_X_ or X is self.reference_input_):
            y = self.reference_y_
        if X is None:
            raise RuntimeError("TabularExperiment has no reference data")
        self._validate_input(X)
        y_array = None if y is None else np.asarray(y)
        reference = self.reference_input_ if drift_reference is None else drift_reference
        if include_permutation_importance:
            if y_array is None:
                raise ValueError("y is required when include_permutation_importance=True")
            self.permutation_importance(
                X,
                y_array,
                n_repeats=permutation_repeats,
            )
        result = {
            "summary": self.summary(),
            "quality": quality_report(X, y_array),
            "drift": None if reference is None else drift_report(reference, X, bins=n_bins),
            "feature_importance": self._feature_importance_report(),
            "permutation_importance": self.permutation_importance_,
            "partial_dependence": self.partial_dependence_ or None,
            "contract": None if self.data_contract is None else self.data_contract.validate(X),
        }
        if y_array is None:
            result["performance"] = None
            return result

        prediction = self.predict(X)
        performance: dict[str, Any] = {"score": float(self.score(X, y_array))}
        if self.task == "classification":
            performance["accuracy"] = float(accuracy(y_array, prediction))
            try:
                probabilities = self.predict_proba(X)
            except AttributeError:
                probabilities = None
            if probabilities is not None:
                probabilities = np.asarray(probabilities, dtype=float)
                performance["confidence"] = {
                    "mean": float(np.mean(np.max(probabilities, axis=1))),
                    "min": float(np.min(np.max(probabilities, axis=1))),
                    "max": float(np.max(np.max(probabilities, axis=1))),
                }
                calibration = {"brier_score": float(brier_score(y_array, probabilities))}
                if np.unique(y_array).size == 2:
                    calibration.update(
                        ece=float(expected_calibration_error(y_array, probabilities, n_bins=n_bins)),
                        mce=float(maximum_calibration_error(y_array, probabilities, n_bins=n_bins)),
                    )
                performance["calibration"] = calibration
        else:
            performance.update(
                r2=float(r2_score(y_array, prediction)),
                mae=float(mean_absolute_error(y_array, prediction)),
                rmse=float(root_mean_squared_error(y_array, prediction)),
            )
        result["performance"] = performance
        return self._store_report(BaseReport(result))

    def summary(self):
        self._require_fitted()
        return BaseResult({
            "task": self.task,
            "search": self.search,
            "best_params": self.best_params_,
            "best_score": self.best_score_,
            "model": self.model.__class__.__name__,
            "has_preprocessing": self.preprocessing is not None,
            "has_data_contract": self.data_contract is not None,
        })


class DataReadinessReport(BaseExperiment):
    """Assess tabular data readiness before modeling or inference."""

    def __init__(self, data_contract=None, *, low_freq=0.01, outlier=1.5, top=5, bins=10):
        super().__init__()
        if data_contract is not None and not isinstance(data_contract, DataContract):
            raise TypeError("data_contract must be a DataContract")
        self.data_contract = data_contract
        self.low_freq = low_freq
        self.outlier = outlier
        self.top = top
        self.bins = int(bins)
        self.reference_ = None
        self.target_ = None

    def fit(self, X, y=None):
        self.reference_ = deepcopy(X)
        self.target_ = None if y is None else np.asarray(y)
        if self.data_contract is not None:
            self.data_contract.fit(X, y)
        self._store_report(self.run(X, y))
        return self

    def run(self, X, y=None, *, reference=None):
        y_array = None if y is None else np.asarray(y)
        reference = self.reference_ if reference is None else reference
        quality = quality_report(
            X,
            y_array,
            low_freq=self.low_freq,
            outlier=self.outlier,
            top=self.top,
        )
        drift = None if reference is None else drift_report(reference, X, bins=self.bins)
        contract = None if self.data_contract is None else self.data_contract.validate(X)
        issues = []
        if quality["missing"]["count"] > 0:
            issues.append("missing_values")
        if quality["duplicate_rows"] > 0:
            issues.append("duplicate_rows")
        if drift is not None and any(
            column.get("psi", column.get("tvd", 0.0)) > 0.2 for column in drift["columns"]
        ):
            issues.append("distribution_drift")
        if contract is not None and not contract["valid"]:
            issues.append("contract_violation")
        status = "ready" if not issues else "review"
        report = BaseReport({
            "status": status,
            "ready": status == "ready",
            "issues": tuple(issues),
            "quality": quality,
            "drift": drift,
            "contract": contract,
        })
        return self._store_report(report)


class _SharedSplits:
    """Replay the same partitions for every candidate, even for stateful splitters."""

    def __init__(self, splitter, X, y, groups):
        self.folds = [
            (np.array(train, copy=True), np.array(test, copy=True))
            for train, test in _split_cv(splitter, np.asarray(X), np.asarray(y), groups)
        ]

    def split(self, X, y=None, groups=None):
        return iter(self.folds)


def compare_tabular_models(
    models, X, y, preprocessing=None, cv=None, scoring=None, task="classification",
    *, groups=None, greater_is_better=None,
):
    """Rank candidates by mean CV score. Raw mae, mse and rmse default to minimization.

    Other metrics (including negative losses) default to maximization.
    For a callable returning a loss, set greater_is_better=False.
    """
    losses = {"mae": mean_absolute_error, "mse": mean_squared_error, "rmse": root_mean_squared_error}
    loss = losses.get(scoring) if isinstance(scoring, str) else None
    if greater_is_better is None:
        greater_is_better = loss is None
    if loss is not None:
        scoring = loss

    if not models:
        raise ValueError("models must be non-empty")

    shared_cv = _SharedSplits(cv, X, y, groups) if hasattr(cv, "split") else cv
    leaderboard = []
    best_name = None
    best_score = -np.inf if greater_is_better else np.inf
    best_experiment = None

    for name, model in models:
        experiment = TabularExperiment(
            model=model,
            preprocessing=preprocessing,
            search=None,
            cv=shared_cv,
            scoring=scoring,
            task=task,
        )
        experiment.fit(X, y, groups=groups)
        scores = experiment.cv_score(X, y, groups=groups)
        experiment.cv = cv
        score = float(np.mean(scores))
        experiment.best_score_ = score
        leaderboard.append((name, float(score)))
        if not np.isfinite(score):
            raise ValueError(f"Non-finite cross-validation score for {name}")
        better = score > best_score if greater_is_better else score < best_score
        if better:
            best_score = float(score)
            best_name = name
            best_experiment = experiment

    leaderboard.sort(key=lambda item: item[1], reverse=greater_is_better)
    return BaseResult({
        "leaderboard": leaderboard,
        "best_name": best_name,
        "best_score": best_score,
        "best_experiment": best_experiment,
    })


__all__ = ["DataReadinessReport", "TabularExperiment", "compare_tabular_models"]
