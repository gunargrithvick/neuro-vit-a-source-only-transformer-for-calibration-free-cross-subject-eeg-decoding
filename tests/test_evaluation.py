import numpy as np
import pytest

from neurovit.evaluation import (
    calibration_metrics,
    compare_independent_participant_distributions,
    compare_paired_scores,
    holm_bonferroni,
    permutation_test_balanced_accuracy,
    stratified_bootstrap_balanced_accuracy_ci,
    subject_metrics,
    summarize_subject_scores,
)


def test_subject_metrics_report_balanced_and_classwise_scores():
    result = subject_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 1, 1]),
    )
    assert result["balanced_accuracy"] == 0.75
    assert result["accuracy"] == 0.75
    assert result["recall_class_0"] == 0.5
    assert result["recall_class_1"] == 1.0
    assert result["confusion_matrix_labels_0_1"] == [[1, 1], [0, 2]]


def test_incomplete_class_subject_does_not_claim_balanced_accuracy():
    result = subject_metrics(np.array([1, 1]), np.array([1, 0]))
    assert result["balanced_accuracy"] is None
    assert result["class_coverage_complete"] is False


def test_summary_is_subject_level_and_uses_strict_above_chance():
    rows = [
        {"balanced_accuracy": 0.5, "accuracy": 0.5, "macro_f1": 0.5, "cohen_kappa": 0.0},
        {"balanced_accuracy": 0.75, "accuracy": 0.75, "macro_f1": 0.7, "cohen_kappa": 0.5},
    ]
    summary = summarize_subject_scores(rows)
    assert summary["balanced_accuracy"]["mean"] == 0.625
    assert summary["balanced_accuracy"]["fraction_above_chance_reference"] == 0.5
    assert summary["balanced_accuracy"]["n_above_chance_reference"] == 1
    assert summary["balanced_accuracy"]["interquartile_range"] == 0.125
    assert summary["balanced_accuracy"]["worst_subject"] == 0.5


def test_permutation_and_bootstrap_preserve_binary_class_coverage():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    permutation = permutation_test_balanced_accuracy(y_true, y_pred, n_permutations=25, seed=3)
    interval = stratified_bootstrap_balanced_accuracy_ci(y_true, y_pred, n_bootstrap=25, seed=4)
    assert 0 <= permutation["permutation_p_value_two_sided"] <= 1
    assert 0 <= interval["bootstrap_ci_lower"] <= interval["bootstrap_ci_upper"] <= 1
    with pytest.raises(ValueError):
        permutation_test_balanced_accuracy(np.zeros(4, dtype=int), np.zeros(4, dtype=int), n_permutations=5)


def test_session_stratified_resampling_preserves_each_session_class_structure():
    y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1])
    sessions = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    permutation = permutation_test_balanced_accuracy(
        y_true, y_pred, sessions=sessions, n_permutations=10, seed=7
    )
    interval = stratified_bootstrap_balanced_accuracy_ci(
        y_true, y_pred, sessions=sessions, n_bootstrap=10, seed=8
    )
    assert permutation["permutation_stratification"] == "session"
    assert interval["bootstrap_stratification"] == "session_and_class"
    with pytest.raises(ValueError):
        permutation_test_balanced_accuracy(
            y_true, y_pred, sessions=np.array([1, 1, 1, 1, 2, 2, 2, 3]), n_permutations=5
        )


def test_multiple_comparison_and_distribution_statistics_are_deterministic():
    corrections = holm_bonferroni([0.01, 0.04, 0.5])
    assert corrections[0]["holm_adjusted_p_value"] <= corrections[2]["holm_adjusted_p_value"]
    independent = compare_independent_participant_distributions(
        [0.55, 0.60, 0.65], [0.45, 0.50, 0.55], n_bootstrap=25, seed=5
    )
    paired = compare_paired_scores([0.7, 0.6, 0.8], [0.5, 0.6, 0.7], n_bootstrap=25, seed=6)
    assert independent["left_n"] == independent["right_n"] == 3
    assert -1 <= independent["cliffs_delta_left_vs_right"] <= 1
    assert paired["n_pairs"] == 3


def test_calibration_metrics_are_finite_and_include_reliability_bins():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([
        [0.80, 0.20],
        [0.40, 0.60],
        [0.25, 0.75],
        [0.10, 0.90],
    ])
    result = calibration_metrics(y_true, probabilities, n_bins=4)
    assert 0.0 <= result["brier_score_class_1"] <= 1.0
    assert 0.0 <= result["expected_calibration_error"] <= 1.0
    assert len(result["reliability_bins"]) == 4
    assert sum(item["count"] for item in result["reliability_bins"]) == 4


@pytest.mark.parametrize("which", ["truth", "prediction"])
def test_subject_metrics_reject_fractional_binary_values(which):
    truth = np.array([0, 1])
    predicted = np.array([0, 1])
    if which == "truth":
        truth = np.array([0.2, 1.2])
    else:
        predicted = np.array([0.2, 1.2])
    with pytest.raises(ValueError, match="binary"):
        subject_metrics(truth, predicted)


def test_calibration_rejects_fractional_labels():
    with pytest.raises(ValueError,match='binary'):
        calibration_metrics(np.array([.2,1.2]),np.array([[.8,.2],[.2,.8]]))


@pytest.mark.parametrize('function',[permutation_test_balanced_accuracy,stratified_bootstrap_balanced_accuracy_ci])
def test_resampling_rejects_fractional_labels_and_sessions(function):
    kwargs={'n_permutations':5} if function is permutation_test_balanced_accuracy else {'n_bootstrap':5}
    with pytest.raises(ValueError,match='binary'):
        function(np.array([.2,1.2,.2,1.2]),np.array([0,1,0,1]),**kwargs)
    with pytest.raises(ValueError,match='Session'):
        function(np.array([0,1,0,1]),np.array([0,1,0,1]),sessions=np.array([1.1,1.1,2.9,2.9]),**kwargs)


def test_exact_float_binary_values_remain_unambiguous():
    assert subject_metrics(np.array([0.,1.]),np.array([0.,1.]))['balanced_accuracy']==1
