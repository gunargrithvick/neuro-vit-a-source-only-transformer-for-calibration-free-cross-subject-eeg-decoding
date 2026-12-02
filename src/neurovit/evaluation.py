"""Participant-level metrics and prespecified exploratory analyses."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from scipy.stats import mannwhitneyu, wilcoxon


def _exact_binary_values(values: np.ndarray, name: str) -> np.ndarray:
    """Reject malformed values before converting unambiguous binary inputs."""
    values = np.asarray(values)
    if (
        values.dtype.kind not in "biuf"
        or not np.isfinite(values).all()
        or not np.isin(values, [0, 1]).all()
    ):
        raise ValueError(f"{name} must contain exact binary values 0 and 1; implicit truncation is forbidden")
    return values.astype(np.int64, copy=False)


def calibration_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    decision_threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Report fixed-bin confidence calibration for a scored target participant.

    This is a descriptive secondary analysis.  It is computed only after target
    predictions are frozen; it never changes the decision rule or model.
    Brier score uses the class-1 probability, while ECE uses confidence of the
    predicted class and correctness.
    """
    y_true = _exact_binary_values(y_true, "Calibration labels")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("Calibration labels must be a non-empty vector")
    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError("Calibration requires both binary ground-truth classes")
    if probabilities.shape != (y_true.size, 2) or not np.isfinite(probabilities).all():
        raise ValueError("Calibration probabilities must be a finite [n, 2] matrix")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("Calibration probabilities must lie in [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Calibration probabilities must sum to one")
    if not 0.0 < float(decision_threshold) < 1.0:
        raise ValueError("decision_threshold must be strictly between 0 and 1")
    if int(n_bins) < 2:
        raise ValueError("n_bins must be at least 2")

    predicted = (probabilities[:, 1] > float(decision_threshold)).astype(np.int64)
    confidence = probabilities[np.arange(y_true.size), predicted]
    correct = predicted == y_true
    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_rows: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(int(n_bins)):
        lower, upper = float(bin_edges[index]), float(bin_edges[index + 1])
        mask = (confidence >= lower) & (
            confidence <= upper if index == int(n_bins) - 1 else confidence < upper
        )
        count = int(np.sum(mask))
        row: dict[str, Any] = {
            "bin_lower": lower,
            "bin_upper": upper,
            "count": count,
            "fraction": float(count / y_true.size),
            "mean_confidence": None,
            "accuracy": None,
            "absolute_gap": None,
        }
        if count:
            mean_confidence = float(np.mean(confidence[mask]))
            accuracy = float(np.mean(correct[mask]))
            gap = abs(accuracy - mean_confidence)
            row.update(
                mean_confidence=mean_confidence,
                accuracy=accuracy,
                absolute_gap=float(gap),
            )
            ece += (count / y_true.size) * gap
        bin_rows.append(row)

    incorrect = ~correct
    return {
        "brier_score_class_1": float(np.mean((probabilities[:, 1] - y_true) ** 2)),
        "expected_calibration_error": float(ece),
        "maximum_calibration_error": float(
            max((row["absolute_gap"] or 0.0) for row in bin_rows)
        ),
        "mean_confidence": float(np.mean(confidence)),
        "mean_confidence_correct": float(np.mean(confidence[correct])) if np.any(correct) else None,
        "mean_confidence_incorrect": float(np.mean(confidence[incorrect])) if np.any(incorrect) else None,
        "accuracy": float(np.mean(correct)),
        "decision_threshold": float(decision_threshold),
        "n_bins": int(n_bins),
        "reliability_bins": bin_rows,
    }


def subject_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y_true = _exact_binary_values(y_true, "Ground-truth labels")
    y_pred = _exact_binary_values(y_pred, "Predictions")
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError("Subject labels and predictions must be aligned non-empty vectors")
    class_coverage = set(np.unique(y_true).tolist()) == {0, 1}
    recalls = recall_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=[0, 1]))
    if not np.isfinite(kappa):
        kappa = float("nan")
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if class_coverage else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "cohen_kappa": kappa,
        "recall_class_0": float(recalls[0]) if np.any(y_true == 0) else None,
        "recall_class_1": float(recalls[1]) if np.any(y_true == 1) else None,
        "support_class_0": int(np.sum(y_true == 0)),
        "support_class_1": int(np.sum(y_true == 1)),
        "class_coverage_complete": bool(class_coverage),
        "confusion_matrix_labels_0_1": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def ranking_metrics(y_true: np.ndarray, probabilities: np.ndarray, *, decision_threshold: float = .5) -> dict[str, Any]:
    """Descriptive score ranking/distributions; never fits a threshold.

    AUROC uses class-1 scores and requires both classes. Histograms have fixed
    edges and quantiles describe frozen predictions, not target calibration.
    Low AUROC is not evidence of an intrinsically undecodable participant.
    """
    labels = _exact_binary_values(y_true, 'Ranking labels')
    probs = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or labels.size == 0 or set(np.unique(labels)) != {0,1}:
        raise ValueError('Ranking requires a nonempty vector containing both classes')
    if probs.shape != (len(labels),2) or not np.isfinite(probs).all():
        raise ValueError('Ranking requires finite aligned [n,2] probabilities')
    if np.any((probs < 0)|(probs > 1)) or not np.allclose(probs.sum(1),1,atol=1e-6,rtol=0):
        raise ValueError('Ranking probabilities must be bounded and sum to one')
    if not np.isfinite(decision_threshold) or not 0 < decision_threshold < 1:
        raise ValueError('Invalid fixed decision threshold')
    score = probs[:,1]
    edges = np.linspace(0,1,21)
    classes = {}
    for cls in (0,1):
        values = score[labels==cls]
        classes[str(cls)] = {'count':len(values),'mean':float(values.mean()),'standard_deviation':float(values.std()),
            'quantiles':dict(zip(('q05','q25','q50','q75','q95'),np.quantile(values,[.05,.25,.5,.75,.95]).tolist(),strict=True)),
            'histogram_counts':np.histogram(values,bins=edges)[0].tolist(),
            'fraction_above_fixed_threshold':float(np.mean(values>decision_threshold))}
    return {'auroc_class_1':float(roc_auc_score(labels,score)),
        'fixed_decision_threshold':float(decision_threshold),'histogram_edges':edges.tolist(),
        'class_1_score_by_true_class':classes,
        'interpretation':'Descriptive ranking and fixed-score distributions, not a fitted threshold, proof of a failure cause, or participant decoding capacity.'}


def summarize_subject_scores(
    fold_rows: Iterable[Mapping[str, Any]],
    chance_reference: float = 0.5,
) -> dict[str, Any]:
    """Summarize fold metrics across subjects without treating folds as independent trials."""
    rows = list(fold_rows)
    if not rows:
        raise ValueError("At least one completed fold is required")
    result: dict[str, Any] = {"n_subjects": len(rows)}
    for metric in ("balanced_accuracy", "accuracy", "macro_f1", "cohen_kappa"):
        values = np.asarray(
            [float(row[metric]) for row in rows if row.get(metric) not in (None, "") and np.isfinite(float(row[metric]))],
            dtype=np.float64,
        )
        if values.size == 0:
            result[metric] = {"n_valid": 0}
            continue
        stats: dict[str, Any] = {
            "n_valid": int(values.size),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "standard_deviation": float(np.std(values, ddof=0)),
            "lower_quartile": float(np.quantile(values, 0.25)),
            "upper_quartile": float(np.quantile(values, 0.75)),
            "interquartile_range": float(np.quantile(values, 0.75) - np.quantile(values, 0.25)),
            "worst_subject": float(np.min(values)),
            "best_subject": float(np.max(values)),
            "range": float(np.max(values) - np.min(values)),
        }
        if metric == "balanced_accuracy":
            n_above_chance = int(np.sum(values > chance_reference))
            stats["n_above_chance_reference"] = n_above_chance
            stats["fraction_above_chance_reference"] = float(n_above_chance / values.size)
            stats["chance_reference"] = float(chance_reference)
        result[metric] = stats
    return result


def _validate_binary_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = _exact_binary_values(y_true, "Ground-truth labels")
    y_pred = _exact_binary_values(y_pred, "Predictions")
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError("Labels and predictions must be aligned non-empty vectors")
    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError("Permutation analysis requires both binary ground-truth classes")
    return y_true, y_pred


def _validate_sessions(sessions: np.ndarray | None, size: int) -> np.ndarray | None:
    if sessions is None:
        return None
    values = np.asarray(sessions)
    if values.ndim != 1 or values.size != size:
        raise ValueError("Session labels must be a one-dimensional vector aligned with trials")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all() or values.size == 0:
        raise ValueError("Session labels must be finite numeric integers and non-empty")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Session labels must be exact integers; implicit truncation is forbidden")
    if values.dtype.kind in "uf" and np.any(values >= 2**63):
        raise ValueError("Session labels exceed the supported integer range")
    if values.dtype.kind == "f" and np.any(values < -(2**63)):
        raise ValueError("Session labels exceed the supported integer range")
    return values.astype(np.int64, copy=False)


def permutation_test_balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_permutations: int = 10_000,
    seed: int = 0,
    chance_reference: float = 0.5,
    sessions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Test one participant's BA against chance while preserving class counts.

    Labels are shuffled within the participant; predictions remain fixed. The
    plus-one correction gives a valid finite Monte-Carlo p-value, and the test
    is two-sided around the configured chance reference.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    y_true, y_pred = _validate_binary_predictions(y_true, y_pred)
    sessions = _validate_sessions(sessions, y_true.size)
    observed = float(balanced_accuracy_score(y_true, y_pred))
    rng = np.random.default_rng(int(seed))
    permuted = np.empty(int(n_permutations), dtype=np.float64)
    shuffled = y_true.copy()
    session_indices = (
        [np.flatnonzero(sessions == session) for session in np.unique(sessions)]
        if sessions is not None else [np.arange(y_true.size)]
    )
    for rows in session_indices:
        if set(np.unique(y_true[rows]).tolist()) != {0, 1}:
            raise ValueError("Each session must contain both binary classes for session-stratified permutation")
    for index in range(permuted.size):
        for rows in session_indices:
            shuffled[rows] = rng.permutation(y_true[rows])
        permuted[index] = balanced_accuracy_score(shuffled, y_pred)
    extreme = np.abs(permuted - float(chance_reference)) >= abs(observed - float(chance_reference))
    p_value = float((int(np.sum(extreme)) + 1) / (permuted.size + 1))
    return {
        "observed_balanced_accuracy": observed,
        "permutation_p_value_two_sided": p_value,
        "n_permutations": int(n_permutations),
        "chance_reference": float(chance_reference),
        "seed": int(seed),
        "permutation_stratification": "session" if sessions is not None else "participant",
    }


def holm_bonferroni(p_values: Iterable[float], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Return Holm-adjusted p-values and rejection decisions in input order."""
    values = np.asarray(list(p_values), dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("p_values must be a non-empty finite vector")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(values.size, dtype=np.float64)
    running = 0.0
    for rank, original_index in enumerate(order):
        candidate = min(1.0, float(values[original_index]) * (values.size - rank))
        running = max(running, candidate)
        adjusted[original_index] = running
    return [
        {
            "raw_p_value": float(values[index]),
            "holm_adjusted_p_value": float(adjusted[index]),
            "significant_after_holm": bool(adjusted[index] < alpha),
        }
        for index in range(values.size)
    ]


def stratified_bootstrap_balanced_accuracy_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_bootstrap: int = 2_000,
    seed: int = 0,
    confidence: float = 0.95,
    sessions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Bootstrap participant BA within session-by-class strata when sessions are supplied."""
    if n_bootstrap < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap count or confidence level")
    y_true, y_pred = _validate_binary_predictions(y_true, y_pred)
    sessions = _validate_sessions(sessions, y_true.size)
    rng = np.random.default_rng(int(seed))
    if sessions is None:
        strata = [np.flatnonzero(y_true == label) for label in (0, 1)]
        stratification = "class"
    else:
        strata = [
            np.flatnonzero((sessions == session) & (y_true == label))
            for session in np.unique(sessions)
            for label in (0, 1)
        ]
        if any(rows.size == 0 for rows in strata):
            raise ValueError("Each session must contain both binary classes for session-stratified bootstrap")
        stratification = "session_and_class"
    scores = np.empty(int(n_bootstrap), dtype=np.float64)
    for index in range(scores.size):
        sampled = np.concatenate([
            rng.choice(stratum, size=stratum.size, replace=True)
            for stratum in strata
        ])
        scores[index] = balanced_accuracy_score(y_true[sampled], y_pred[sampled])
    tail = (1.0 - confidence) / 2.0
    return {
        "bootstrap_ci_lower": float(np.quantile(scores, tail)),
        "bootstrap_ci_upper": float(np.quantile(scores, 1.0 - tail)),
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence),
        "seed": int(seed),
        "bootstrap_stratification": stratification,
    }


def _cliffs_delta(left: np.ndarray, right: np.ndarray) -> float:
    comparisons = left[:, None] - right[None, :]
    return float((np.sum(comparisons > 0) - np.sum(comparisons < 0)) / comparisons.size)


def compare_independent_participant_distributions(
    left: Iterable[float],
    right: Iterable[float],
    *,
    n_bootstrap: int = 2_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compare two different-participant distributions without pooling them."""
    left_values = np.asarray(list(left), dtype=np.float64)
    right_values = np.asarray(list(right), dtype=np.float64)
    if left_values.size < 2 or right_values.size < 2 or not np.isfinite(left_values).all() or not np.isfinite(right_values).all():
        raise ValueError("Each independent distribution needs at least two finite values")
    result = mannwhitneyu(left_values, right_values, alternative="two-sided", method="auto")
    rng = np.random.default_rng(int(seed))
    median_differences = np.empty(n_bootstrap, dtype=np.float64)
    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        left_sample = rng.choice(left_values, size=left_values.size, replace=True)
        right_sample = rng.choice(right_values, size=right_values.size, replace=True)
        median_differences[index] = np.median(left_sample) - np.median(right_sample)
        deltas[index] = _cliffs_delta(left_sample, right_sample)
    tail = (1.0 - confidence) / 2.0
    return {
        "left_n": int(left_values.size),
        "right_n": int(right_values.size),
        "left_median": float(np.median(left_values)),
        "right_median": float(np.median(right_values)),
        "median_difference_left_minus_right": float(np.median(left_values) - np.median(right_values)),
        "mann_whitney_u": float(result.statistic),
        "mann_whitney_p_value_two_sided": float(result.pvalue),
        "cliffs_delta_left_vs_right": _cliffs_delta(left_values, right_values),
        "bootstrap_median_difference_ci_lower": float(np.quantile(median_differences, tail)),
        "bootstrap_median_difference_ci_upper": float(np.quantile(median_differences, 1.0 - tail)),
        "bootstrap_cliffs_delta_ci_lower": float(np.quantile(deltas, tail)),
        "bootstrap_cliffs_delta_ci_upper": float(np.quantile(deltas, 1.0 - tail)),
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence),
        "seed": int(seed),
    }


def compare_paired_scores(
    first: Iterable[float],
    second: Iterable[float],
    *,
    n_bootstrap: int = 2_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compare paired participant/session scores with a safe Wilcoxon fallback."""
    first_values = np.asarray(list(first), dtype=np.float64)
    second_values = np.asarray(list(second), dtype=np.float64)
    if first_values.size != second_values.size or first_values.size < 2 or not np.isfinite(first_values).all() or not np.isfinite(second_values).all():
        raise ValueError("Paired comparison requires at least two aligned finite vectors")
    differences = first_values - second_values
    if np.allclose(differences, 0.0):
        statistic, p_value = 0.0, 1.0
    else:
        result = wilcoxon(first_values, second_values, zero_method="wilcox", alternative="two-sided", method="auto")
        statistic, p_value = float(result.statistic), float(result.pvalue)
    rng = np.random.default_rng(int(seed))
    boot_differences = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        sample = rng.choice(differences, size=differences.size, replace=True)
        boot_differences[index] = np.median(sample)
    tail = (1.0 - confidence) / 2.0
    return {
        "n_pairs": int(first_values.size),
        "first_median": float(np.median(first_values)),
        "second_median": float(np.median(second_values)),
        "median_difference_first_minus_second": float(np.median(differences)),
        "wilcoxon_statistic": statistic,
        "wilcoxon_p_value_two_sided": p_value,
        "bootstrap_median_difference_ci_lower": float(np.quantile(boot_differences, tail)),
        "bootstrap_median_difference_ci_upper": float(np.quantile(boot_differences, 1.0 - tail)),
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence),
        "seed": int(seed),
    }
