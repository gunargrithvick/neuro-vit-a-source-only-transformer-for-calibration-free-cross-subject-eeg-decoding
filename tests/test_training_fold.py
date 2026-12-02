import numpy as np
import torch
import pytest

from neurovit.data import EEGDataset
from neurovit.model import NeuroViTConfig
from neurovit.training import TrainingConfig, run_loso_fold


def test_end_to_end_fold_trains_source_only_and_scores_target():
    rng = np.random.default_rng(9)
    subjects = np.repeat(np.arange(6), 8)
    y = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64), 6)
    X = rng.normal(size=(len(y), 4, 32)).astype(np.float32)
    X[y == 1, 1, :] += 0.1
    dataset = EEGDataset(
        X=X,
        y=y,
        subjects=subjects,
        sampling_rate_hz=128,
        channel_names=np.array(["C1", "C2", "C3", "C4"]),
        metadata={},
        sessions=np.tile(np.array([1, 1, 2, 2, 1, 1, 2, 2]), 6),
    )
    model_config = NeuroViTConfig(
        patch_size=8,
        embedding_dim=16,
        temporal_depth=1,

        attention_heads=4,
        max_channels=8,
        max_temporal_patches=8,
        dropout=0.0,
    )
    training_config = TrainingConfig(
        seed=13,
        validation_subject_fraction=0.25,
        max_epochs=2,
        early_stopping_patience=2,
        min_delta=0.0,
        batch_size=16,
        mixed_precision=False,
    )
    progress = []
    row, checkpoint, prediction_artifact = run_loso_fold(
        dataset,
        "synthetic_test",
        5,
        model_config,
        training_config,
        torch.device("cpu"),
        progress_callback=progress.append,
    )
    assert row["held_out_subject"] == "5"
    assert row["n_outer_source_subjects"] == 5
    assert row["class_coverage_complete"] is True
    audit = row["leakage_audit"]
    assert audit["target_subject_in_outer_source"] is False
    assert audit["target_subject_in_source_validation"] is False
    assert audit["target_used_for_normalization_fit"] is False
    assert audit["target_labels_loaded_with_input_archive"] is True
    assert audit["target_labels_loaded_but_not_consumed_before_scoring"] is True
    assert audit["target_labels_used_for_training_selection_or_inference"] is False
    assert audit["target_labels_indexed_for_scoring_after_prediction"] is True
    assert row["target_session_count"] == 2
    assert set(row["target_session_metrics"]) == {"1", "2"}
    assert row["source_train_label_counts_for_epoch_selection"] == {"0": 16, "1": 16}
    assert row["source_validation_label_counts_for_epoch_selection"] == {"0": 4, "1": 4}
    assert row["best_source_validation_diagnostics"]["label_counts"] == {"0": 4, "1": 4}
    assert row["selected_decision_threshold"] == training_config.decision_threshold == 0.5
    assert len(row["source_validation_selection_history"]) >= 1
    assert all(
        item["epoch_selection_decision_threshold"] == training_config.epoch_selection_threshold
        for item in row["source_validation_selection_history"]
    )
    assert "thresholded_subject_macro_balanced_accuracy" in row["best_source_validation_diagnostics"]
    assert row["final_source_refit_history"]
    assert row["final_source_training_diagnostics"]["label_counts"] == {"0": 20, "1": 20}
    assert "exact ties" in row["epoch_selection_rule"]
    assert all("train_evaluation_cross_entropy" in h for h in row["source_validation_selection_history"])
    assert set(row["target_prediction_class_counts"]) == {"0", "1", "predicted_0", "predicted_1"}
    assert set(row["target_probability_diagnostics"]) >= {
        "mean_probability_class_0",
        "mean_probability_class_1",
        "minimum_probability",
        "maximum_probability",
    }
    assert all(
        session_metrics["class_coverage_complete"]
        for session_metrics in row["target_session_metrics"].values()
    )
    assert 1 <= row["selected_epoch_count"] <= 2
    assert checkpoint["held_out_subject"] == "5"
    assert "model_state_dict" in checkpoint
    assert prediction_artifact["y_true"].shape == prediction_artifact["y_pred"].shape
    assert prediction_artifact["probabilities"].shape == (len(prediction_artifact["y_true"]), 2)
    assert np.isclose(float(prediction_artifact["decision_threshold"]), row["selected_decision_threshold"])
    assert np.isfinite(prediction_artifact["probabilities"]).all()
    assert np.allclose(prediction_artifact["probabilities"].sum(axis=1), 1.0, atol=1e-5)
    assert np.array_equal(prediction_artifact["sessions"], dataset.sessions[dataset.subjects == 5])
    assert progress[0]["phase"] == "source_partition_ready"
    assert any(item["phase"] == "source_validation_epoch_selection" for item in progress)
    assert any(item["phase"] == "final_source_refit" for item in progress)
    assert progress[-1]["phase"] == "target_scoring"


@pytest.mark.parametrize("worse_score", [False, True])
def test_epoch_selection_uses_loss_only_for_equal_balanced_accuracy(monkeypatch, worse_score):
    import neurovit.training as training

    monkeypatch.setattr(training, "_train_epoch", lambda *a, **k: 0.69)
    validation_calls = []

    def diagnostics(model, loader, subjects, device, include_arrays=False, **kwargs):
        if include_arrays:
            validation_calls.append(1)
        epoch = max(len(validation_calls), 1)
        score = 0.49 if worse_score and epoch > 1 else 0.5
        result = {
            "cross_entropy": 0.71 - 0.001 * epoch,
            "balanced_accuracy": score, "subject_macro_balanced_accuracy": score,
            "subject_balanced_accuracy": {"1": score},
            "recall_class_0": 0.0, "recall_class_1": 1.0,
            "label_counts": {"0": 1, "1": 1},
            "prediction_counts": {"predicted_0": 0, "predicted_1": 2},
            "probability_diagnostics": {},
        }
        if include_arrays:
            result["_labels_array"] = np.array([0, 1])
            result["_probabilities_array"] = np.array([[0.4, 0.6], [0.4, 0.6]])
        return result

    monkeypatch.setattr(training, "_validation_diagnostics", diagnostics)
    x = np.zeros((2, 2, 16), dtype=np.float32)
    result = training._fit_select_epoch(
        x, np.array([0, 1]), x, np.array([0, 1]), np.array([0, 0]), np.array([1, 1]),
        NeuroViTConfig(embedding_dim=8, attention_heads=2, temporal_depth=1),
        TrainingConfig(max_epochs=10, early_stopping_patience=2, mixed_precision=False),
        torch.device("cpu"), 2,
    )
    assert result["selected_epoch_count"] == (1 if worse_score else 10)
    assert result["epochs_observed"] == (3 if worse_score else 10)


def test_near_optimal_rule_selects_earliest_eligible_source_epoch(monkeypatch):
    import neurovit.training as training
    scores = [0.60, 0.70, 0.705, 0.704]
    calls = []
    monkeypatch.setattr(training, "_train_epoch", lambda *a, **k: 0.69)
    def diagnostics(model, loader, subjects, device, include_arrays=False, **kwargs):
        if include_arrays:
            calls.append(1)
        index = max(len(calls)-1, 0)
        score = scores[index]
        row = {'cross_entropy': 0.7-index*0.01, 'balanced_accuracy': score,
               'subject_macro_balanced_accuracy': score,
               'subject_balanced_accuracy': {'1': score},
               'recall_class_0': 0.6, 'recall_class_1': 0.8,
               'label_counts': {'0': 1, '1': 1}, 'prediction_counts': {},
               'probability_diagnostics': {}}
        if include_arrays:
            row['_labels_array'] = np.array([0, 1])
            row['_probabilities_array'] = np.array([[0.8, 0.2], [0.2, 0.8]])
        return row
    monkeypatch.setattr(training, "_validation_diagnostics", diagnostics)
    x = np.zeros((2, 2, 16), np.float32)
    result = training._fit_select_epoch(
        x, np.array([0, 1]), x, np.array([0, 1]), np.array([0, 0]), np.array([1, 1]),
        NeuroViTConfig(embedding_dim=8, attention_heads=2, temporal_depth=1),
        TrainingConfig(max_epochs=4, early_stopping_patience=4, mixed_precision=False,
                       epoch_selection_tolerance=0.01), torch.device('cpu'), 2)
    assert result['selected_epoch_count'] == 2
    assert result['maximum_observed_source_validation_macro_balanced_accuracy'] == 0.705
    assert result['best_source_validation_macro_balanced_accuracy'] == 0.70
    assert result['best_source_validation_diagnostics']['cross_entropy'] == 0.69
    assert result['best_source_training_diagnostics']['cross_entropy'] == 0.70
