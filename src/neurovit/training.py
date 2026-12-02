"""Deterministic source-only training and final held-out-subject scoring."""

from __future__ import annotations

import gc
import hashlib
import os
import random
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

# Set this before importing CUDA-enabled PyTorch so deterministic cuBLAS
# kernels can be selected when the environment supports them.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .data import EEGDataset
from .evaluation import subject_metrics
from .model import NeuroViT, NeuroViTConfig
from .protocol import (
    apply_channel_standardizer,
    fit_channel_standardizer,
    loso_indices,
    source_train_validation_split,
)


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    split_seed: int | None = None
    validation_subject_fraction: float = 0.2
    max_epochs: int = 30
    early_stopping_patience: int = 6
    min_delta: float = 0.0001
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip_norm: float = 1.0
    mixed_precision: bool = True
    epoch_selection_threshold: float = 0.5
    epoch_selection_tolerance: float = 0.0
    decision_threshold: float = 0.5
    subject_balanced_sampling: bool = True

    def validate(self) -> None:
        numeric = (self.learning_rate, self.weight_decay, self.gradient_clip_norm,
                   self.min_delta, self.validation_subject_fraction, self.epoch_selection_tolerance)
        if not all(np.isfinite(value) for value in numeric) or self.min_delta < 0:
            raise ValueError("Training parameters must be finite and min_delta non-negative")
        if self.seed < 0 or self.max_epochs < 1 or self.early_stopping_patience < 1:
            raise ValueError("Seed and training duration/patience are invalid")
        if self.split_seed is not None and (not isinstance(self.split_seed, int) or self.split_seed < 0):
            raise ValueError("split_seed must be a nonnegative integer or None")
        if not 0 < self.validation_subject_fraction < 1:
            raise ValueError("validation_subject_fraction must be between 0 and 1")
        if self.batch_size < 1 or self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Batch size, learning rate, or weight decay is invalid")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        if not 0.0 < self.epoch_selection_threshold < 1.0:
            raise ValueError("epoch_selection_threshold must be strictly between 0 and 1")
        if not 0.0 <= self.epoch_selection_tolerance < 1.0:
            raise ValueError("epoch_selection_tolerance must be in [0, 1)")
        if not 0.0 < self.decision_threshold < 1.0:
            raise ValueError("decision_threshold must be strictly between 0 and 1")


def stable_fold_seed(base_seed: int, dataset_name: str, subject_id: object) -> int:
    payload = f"{base_seed}|{dataset_name}|{subject_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "little")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        # PyTorch's flash/memory-efficient SDP backward kernels can be
        # nondeterministic. Force the deterministic math implementation.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def _loader(
    X: np.ndarray,
    y: np.ndarray | None,
    batch_size: int,
    shuffle: bool,
    seed: int,
    subjects: np.ndarray | None = None,
    subject_balanced_sampling: bool = False,
) -> DataLoader:
    X = np.ascontiguousarray(X, dtype=np.float32)
    tensors = [torch.from_numpy(X)]
    generator = torch.Generator()
    generator.manual_seed(seed)
    if y is not None:
        y = np.ascontiguousarray(y, dtype=np.int64)
        if y.shape != (len(X),):
            raise ValueError("Labels do not match the input trial count")
        tensors.append(torch.from_numpy(y))
    if subject_balanced_sampling:
        if subjects is None:
            raise ValueError("Subject-balanced sampling requires subject IDs")
        subjects = np.asarray(subjects)
        if subjects.shape != (len(X),):
            raise ValueError("Subject IDs do not match the input trial count")
        unique_subjects, inverse, counts = np.unique(
            subjects, return_inverse=True, return_counts=True
        )
        if unique_subjects.size < 1 or np.any(counts <= 0):
            raise ValueError("Subject-balanced sampling requires non-empty subject groups")
        # Each source participant receives equal expected sampling mass, while
        # validation and target loaders remain ordinary deterministic loaders.
        weights = 1.0 / counts[inverse].astype(np.float64)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(X),
            replacement=True,
            generator=generator,
        )
        return DataLoader(
            TensorDataset(*tensors),
            batch_size=batch_size,
            sampler=sampler,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    return DataLoader(
        TensorDataset(*tensors),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def _autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return torch.autocast(device_type="cpu", enabled=False)


def _predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    decision_threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < float(decision_threshold) < 1.0:
        raise ValueError("decision_threshold must be strictly between 0 and 1")
    model.eval()
    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for (X,) in loader:
            logits = model(X.to(device, non_blocking=True))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Inference produced non-finite logits")
            probs = torch.softmax(logits.float(), dim=1)
            if not torch.isfinite(probs).all():
                raise FloatingPointError("Inference produced non-finite probabilities")
            # Exact threshold ties follow the same class-0 convention as logits.argmax.
            predictions.append((probs[:, 1] > float(decision_threshold)).long().cpu().numpy())
            probabilities.append(probs.cpu().numpy().astype(np.float32, copy=False))
    if not predictions:
        raise ValueError("Cannot predict an empty trial set")
    predicted = np.concatenate(predictions)
    predicted_probabilities = np.concatenate(probabilities)
    if predicted_probabilities.shape != (len(predicted), 2):
        raise AssertionError("Binary prediction probabilities have an unexpected shape")
    return predicted, predicted_probabilities


def _class_counts(labels: np.ndarray, predictions: np.ndarray | None = None) -> dict[str, int]:
    """Return JSON-safe binary class counts for diagnostics."""
    labels = np.asarray(labels, dtype=np.int64)
    result = {"0": int(np.sum(labels == 0)), "1": int(np.sum(labels == 1))}
    if predictions is not None:
        predictions = np.asarray(predictions, dtype=np.int64)
        result["predicted_0"] = int(np.sum(predictions == 0))
        result["predicted_1"] = int(np.sum(predictions == 1))
    return result


def _probability_diagnostics(
    probabilities: np.ndarray,
    decision_threshold: float = 0.5,
) -> dict[str, float]:
    """Summarize binary probabilities using the configured decision rule."""
    if not 0.0 < float(decision_threshold) < 1.0:
        raise ValueError("decision_threshold must be strictly between 0 and 1")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2 or not np.isfinite(probabilities).all():
        raise ValueError("Expected finite binary probability matrix")
    return {
        "mean_probability_class_0": float(np.mean(probabilities[:, 0])),
        "mean_probability_class_1": float(np.mean(probabilities[:, 1])),
        "std_probability_class_0": float(np.std(probabilities[:, 0], ddof=0)),
        "std_probability_class_1": float(np.std(probabilities[:, 1], ddof=0)),
        "minimum_probability": float(np.min(probabilities)),
        "maximum_probability": float(np.max(probabilities)),
        "decision_threshold": float(decision_threshold),
        "fraction_predicted_class_1": float(
            np.mean(probabilities[:, 1] > float(decision_threshold))
        ),
    }


def _validation_diagnostics(
    model: nn.Module,
    loader: DataLoader,
    subjects: np.ndarray,
    device: torch.device,
    include_arrays: bool = False,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    """Collect source-validation diagnostics without changing model selection."""
    if not 0.0 < float(decision_threshold) < 1.0:
        raise ValueError("decision_threshold must be strictly between 0 and 1")
    model.eval()
    criterion = nn.CrossEntropyLoss()
    labels_all: list[np.ndarray] = []
    predictions_all: list[np.ndarray] = []
    probabilities_all: list[np.ndarray] = []
    total_loss = 0.0
    total_trials = 0
    with torch.inference_mode():
        for X, labels in loader:
            logits = model(X.to(device, non_blocking=True))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Source-validation inference produced non-finite logits")
            loss = criterion(logits.float(), labels.to(device, non_blocking=True))
            probs = torch.softmax(logits.float(), dim=1)
            labels_all.append(labels.numpy())
            predictions_all.append((probs[:, 1] > decision_threshold).long().cpu().numpy())
            probabilities_all.append(probs.cpu().numpy().astype(np.float32, copy=False))
            total_loss += float(loss.cpu()) * len(labels)
            total_trials += len(labels)
    if total_trials == 0:
        raise ValueError("Source-validation loader is empty")
    labels = np.concatenate(labels_all)
    predictions = np.concatenate(predictions_all)
    probabilities = np.concatenate(probabilities_all)
    if len(labels) != len(subjects):
        raise AssertionError("Validation subject IDs do not align with validation predictions")
    per_subject: dict[str, float] = {}
    per_subject_diagnostics: dict[str, dict[str, Any]] = {}
    for subject_id in np.unique(subjects):
        mask = subjects == subject_id
        if set(np.unique(labels[mask]).tolist()) != {0, 1}:
            raise ValueError(f"Source-validation subject {subject_id!r} lacks a class")
        per_subject[str(subject_id)] = float(
            balanced_accuracy_score(labels[mask], predictions[mask])
        )
        y, p = labels[mask], predictions[mask]
        per_subject_diagnostics[str(subject_id)] = {
            "recall_class_0": float(np.mean(p[y == 0] == 0)),
            "recall_class_1": float(np.mean(p[y == 1] == 1)),
            "prediction_counts": _class_counts(y, p),
            "probability_diagnostics": _probability_diagnostics(probabilities[mask], decision_threshold),
        }
    recalls = np.asarray(
        [
            float(np.mean(predictions[labels == label] == label))
            if np.any(labels == label)
            else 0.0
            for label in (0, 1)
        ],
        dtype=np.float64,
    )
    diagnostics = {
        "cross_entropy": float(total_loss / total_trials),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "recall_class_0": float(recalls[0]),
        "recall_class_1": float(recalls[1]),
        "subject_macro_balanced_accuracy": float(np.mean(list(per_subject.values()))),
        "subject_balanced_accuracy": per_subject,
        "subject_class_diagnostics": per_subject_diagnostics,
        "label_counts": _class_counts(labels),
        "prediction_counts": _class_counts(labels, predictions),
        "probability_diagnostics": _probability_diagnostics(probabilities, decision_threshold),
    }
    if include_arrays:
        diagnostics["_labels_array"] = labels
        diagnostics["_probabilities_array"] = probabilities
    return diagnostics


def _score_fixed_source_validation_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    subjects: np.ndarray,
    threshold: float,
) -> tuple[float, float, dict[str, float]]:
    """Score the predeclared binary threshold on source validation only."""
    if not 0.0 < float(threshold) < 1.0:
        raise ValueError("threshold must be strictly between 0 and 1")
    predictions = (np.asarray(probabilities)[:, 1] > float(threshold)).astype(np.int64)
    per_subject = {
        str(subject_id): float(
            balanced_accuracy_score(labels[subjects == subject_id], predictions[subjects == subject_id])
        )
        for subject_id in np.unique(subjects)
    }
    score = float(np.mean(list(per_subject.values())))
    return float(threshold), score, per_subject


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    config: TrainingConfig,
    amp_enabled: bool,
    step_counts: dict[str, int] | None = None,
) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_trials = 0
    for X, labels in loader:
        X = X.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, amp_enabled):
            logits = model(X)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            raise FloatingPointError("Training produced non-finite loss or logits")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if step_counts is not None:
            step_counts["attempted"] += 1
            # GradScaler lowers its scale when a non-finite gradient causes
            # the optimizer step to be skipped; disabled AMP always applies it.
            skipped = bool(amp_enabled and scaler.get_scale() < scale_before)
            step_counts["skipped"] += int(skipped)
            step_counts["applied"] += int(not skipped)
        total_loss += float(loss.detach().float().cpu()) * len(labels)
        total_trials += len(labels)
    if total_trials == 0:
        raise ValueError("Training loader is empty")
    return total_loss / total_trials


def _fit_select_epoch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    train_subjects: np.ndarray,
    validation_subjects: np.ndarray,
    model_config: NeuroViTConfig,
    training_config: TrainingConfig,
    device: torch.device,
    seed: int,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    retain_state: bool = False,
) -> dict[str, Any]:
    """Use source-only validation to choose epoch count, never a target fold."""
    seed_everything(seed)
    train_loader = _loader(
        X_train,
        y_train,
        training_config.batch_size,
        True,
        seed + 11,
        subjects=train_subjects,
        subject_balanced_sampling=training_config.subject_balanced_sampling,
    )
    train_eval_loader = _loader(
        X_train, y_train, training_config.batch_size, False, seed + 15
    )
    validation_loader = _loader(
        X_validation, y_validation, training_config.batch_size, False, seed + 13
    )
    model = NeuroViT(model_config).to(device)
    initial_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if retain_state else None
    retained_states: dict[int, dict[str, torch.Tensor]] = {}
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    amp_enabled = training_config.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    epoch_selection_threshold = float(training_config.epoch_selection_threshold)
    # Epoch selection uses one fixed, predeclared decision threshold. No
    # threshold is tuned after the epoch is selected, so validation outcomes
    # cannot be used to adapt the target decision rule.
    best_score = -1.0
    best_validation_loss = float("inf")
    best_epoch = 1
    best_validation_by_subject: dict[str, float] = {}
    best_validation_diagnostics: dict[str, Any] | None = None
    best_training_diagnostics: dict[str, Any] | None = None
    best_validation_labels: np.ndarray | None = None
    best_validation_probabilities: np.ndarray | None = None
    best_validation_subject_ids: np.ndarray | None = None
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    selection_candidates: list[tuple[int, float, dict[str, Any], dict[str, Any]]] = []
    step_counts = {"attempted": 0, "applied": 0, "skipped": 0}

    for epoch in range(1, training_config.max_epochs + 1):
        train_loss = _train_epoch(
            model, train_loader, optimizer, scaler, device, training_config, amp_enabled, step_counts
        )
        training_diagnostics = _validation_diagnostics(
            model, train_eval_loader, train_subjects, device, include_arrays=False,
            decision_threshold=epoch_selection_threshold,
        )
        validation_diagnostics = _validation_diagnostics(
            model, validation_loader, validation_subjects, device, include_arrays=True,
            decision_threshold=epoch_selection_threshold,
        )
        validation_score = validation_diagnostics["subject_macro_balanced_accuracy"]
        if retain_state:
            # The tolerance rule can select an earlier epoch after observing
            # later source validation scores. Keep independent CPU snapshots.
            retained_states[epoch] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        validation_by_subject = validation_diagnostics["subject_balanced_accuracy"]
        if training_config.epoch_selection_tolerance > 0:
            # Model snapshots are retained separately only when requested by
            # the checkpoint-versus-refit study.
            selection_candidates.append((epoch, validation_score, training_diagnostics, validation_diagnostics))
        history.append(
            {
                "epoch": epoch,
                "optimizer_step_counts": dict(step_counts),
                "train_cross_entropy": train_loss,
                # Unlike stochastic minibatch loss above, this is measured
                # with dropout disabled, like the validation loss.
                "train_evaluation_cross_entropy": training_diagnostics["cross_entropy"],
                "train_balanced_accuracy": training_diagnostics["balanced_accuracy"],
                "train_recall_class_0": training_diagnostics["recall_class_0"],
                "train_recall_class_1": training_diagnostics["recall_class_1"],
                "train_subject_macro_balanced_accuracy": training_diagnostics[
                    "subject_macro_balanced_accuracy"
                ],
                "train_label_counts": training_diagnostics["label_counts"],
                "train_prediction_counts": training_diagnostics["prediction_counts"],
                "train_probability_diagnostics": training_diagnostics[
                    "probability_diagnostics"
                ],
                "validation_cross_entropy": validation_diagnostics["cross_entropy"],
                "validation_balanced_accuracy": validation_diagnostics["balanced_accuracy"],
                "validation_recall_class_0": validation_diagnostics["recall_class_0"],
                "validation_recall_class_1": validation_diagnostics["recall_class_1"],
                "validation_subject_macro_balanced_accuracy": validation_score,
                "validation_label_counts": validation_diagnostics["label_counts"],
                "validation_prediction_counts": validation_diagnostics["prediction_counts"],
                "validation_probability_diagnostics": validation_diagnostics["probability_diagnostics"],
                "epoch_selection_decision_threshold": epoch_selection_threshold,
            }
        )
        # Do not tune the threshold while choosing the epoch.  This keeps the
        # stopping rule fixed and prevents repeated validation optimization.
        validation_loss = float(validation_diagnostics["cross_entropy"])
        # Balanced accuracy is discrete and can plateau at 0.5 while the
        # probabilities still improve. Resolve exact score ties using source
        # validation CE, never target data or a tuned decision threshold.
        # Do not accept a lower BA merely because its loss is lower.
        score_improved = validation_score > best_score + training_config.min_delta
        loss_breaks_tie = (
            abs(validation_score - best_score) <= 1e-12
            and validation_loss < best_validation_loss - 1e-6
        )
        if score_improved or loss_breaks_tie:
            best_score = validation_score
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_validation_by_subject = validation_by_subject
            best_validation_diagnostics = {
                key: value for key, value in validation_diagnostics.items()
                if not key.startswith("_")
            }
            best_training_diagnostics = {
                key: value
                for key, value in training_diagnostics.items()
                if not key.startswith("_")
            }
            best_validation_labels = validation_diagnostics["_labels_array"].copy()
            best_validation_probabilities = validation_diagnostics["_probabilities_array"].copy()
            best_validation_subject_ids = np.asarray(validation_subjects).copy()
            stale_epochs = 0
        else:
            stale_epochs += 1
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "source_validation_epoch_selection",
                    "epoch": int(epoch),
                    "max_epochs": int(training_config.max_epochs),
                    "validation_balanced_accuracy": float(
                        validation_diagnostics["balanced_accuracy"]
                    ),
                    "validation_subject_macro_balanced_accuracy": float(validation_score),
                    "train_cross_entropy": float(train_loss),
                    "train_evaluation_cross_entropy": float(training_diagnostics["cross_entropy"]),
                    "selection_improvement": (
                        "balanced_accuracy" if score_improved else
                        "validation_loss_tiebreak" if loss_breaks_tie else "none"
                    ),
                    "stale_epochs": int(stale_epochs),
                }
            )
        if stale_epochs >= training_config.early_stopping_patience:
            break

    maximum_observed_score = max(item["validation_subject_macro_balanced_accuracy"] for item in history)
    if training_config.epoch_selection_tolerance > 0:
        cutoff = maximum_observed_score - training_config.epoch_selection_tolerance
        best_epoch, best_score, train_diag, val_diag = next(
            item for item in selection_candidates if item[1] >= cutoff - 1e-12
        )
        best_training_diagnostics = {k: v for k, v in train_diag.items() if not k.startswith("_")}
        best_validation_diagnostics = {k: v for k, v in val_diag.items() if not k.startswith("_")}
        best_validation_by_subject = val_diag["subject_balanced_accuracy"]
        best_validation_labels = val_diag["_labels_array"].copy()
        best_validation_probabilities = val_diag["_probabilities_array"].copy()
        best_validation_subject_ids = np.asarray(validation_subjects).copy()

    del model, optimizer, scaler, train_loader, train_eval_loader, validation_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    if best_validation_diagnostics is None:
        raise AssertionError("Source-validation selection did not evaluate an epoch")
    if best_training_diagnostics is None:
        raise AssertionError("Source-training diagnostics were not retained")
    if (
        best_validation_labels is None
        or best_validation_probabilities is None
        or best_validation_subject_ids is None
    ):
        raise AssertionError("Best source-validation arrays were not retained")

    # Score the predeclared threshold on source validation only. Target data
    # are never involved, and no threshold is adapted to any held-out subject.
    best_decision_threshold, threshold_score, threshold_by_subject = _score_fixed_source_validation_threshold(
        best_validation_labels,
        best_validation_probabilities,
        best_validation_subject_ids,
        training_config.decision_threshold,
    )
    best_validation_diagnostics["epoch_selection_decision_threshold"] = epoch_selection_threshold
    best_validation_diagnostics["source_validation_threshold"] = best_decision_threshold
    best_validation_diagnostics["thresholded_subject_balanced_accuracy"] = threshold_by_subject
    best_validation_diagnostics["thresholded_subject_macro_balanced_accuracy"] = threshold_score
    result = {
        "selected_epoch_count": int(best_epoch),
        "best_source_validation_macro_balanced_accuracy": float(best_score),
        "best_source_validation_thresholded_macro_balanced_accuracy": float(threshold_score),
        "best_source_validation_subject_scores": best_validation_by_subject,
        "best_source_validation_diagnostics": best_validation_diagnostics,
        "best_source_training_diagnostics": best_training_diagnostics,
        "selected_decision_threshold": float(best_decision_threshold),
        "epochs_observed": int(epoch),
        "selection_history": history,
        "maximum_observed_source_validation_macro_balanced_accuracy": float(maximum_observed_score),
        "epoch_selection_tolerance": float(training_config.epoch_selection_tolerance),
        "epoch_selection_rule": (
            "Earliest observed epoch within the configured absolute tolerance of the maximum source-validation participant-macro balanced accuracy. No target data used; the tolerance is an engineering selection rule, not a statistical equivalence margin."
            if training_config.epoch_selection_tolerance > 0 else
            "Source-validation participant-macro balanced accuracy; exact ties resolved by lower validation cross-entropy (minimum reduction 1e-6). Lower balanced accuracy never wins a loss tie-break. Patience resets on either accepted improvement."
        ),
    }
    if retain_state:
        result["selected_model_state_dict"] = retained_states[best_epoch]
        result["initial_model_state_dict"] = initial_state
    return result


def _fit_final_source_model(
    X_source: np.ndarray,
    y_source: np.ndarray,
    source_subjects: np.ndarray,
    model_config: NeuroViTConfig,
    training_config: TrainingConfig,
    epochs: int,
    device: torch.device,
    seed: int,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    initial_state_dict: dict[str, torch.Tensor] | None = None,
    phase: str = "final_source_refit",
) -> tuple[NeuroViT, list[dict[str, float]]]:
    """Refit a permitted source pool for a source-selected epoch count."""
    if epochs < 1:
        raise ValueError("Refitting requires a positive epoch count")
    seed_everything(seed + 1)
    loader = _loader(
        X_source,
        y_source,
        training_config.batch_size,
        True,
        seed + 17,
        subjects=source_subjects,
        subject_balanced_sampling=training_config.subject_balanced_sampling,
    )
    model = NeuroViT(model_config).to(device)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict, strict=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    amp_enabled = training_config.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history: list[dict[str, float]] = []
    step_counts = {"attempted": 0, "applied": 0, "skipped": 0}
    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(
            model, loader, optimizer, scaler, device, training_config, amp_enabled, step_counts
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": phase,
                    "epoch": int(epoch),
                    "max_epochs": int(epochs),
                    "train_cross_entropy": float(train_loss),
                }
            )
        history.append({"epoch": float(epoch), "train_cross_entropy": float(train_loss),
                        "optimizer_step_counts": dict(step_counts)})
    model.eval()
    del optimizer, scaler, loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return model, history


def run_loso_fold(
    dataset: EEGDataset,
    dataset_name: str,
    held_out_subject: object,
    model_config: NeuroViTConfig,
    training_config: TrainingConfig,
    device: torch.device,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Run one fully source-only LOSO fold and score target labels last.

    Returns (metrics_row, checkpoint_payload, prediction_artifact). The dataset
    container includes labels because the archive is loaded as one verified unit,
    but target labels are not indexed or used for training, validation,
    normalization, model selection, or inference. They are indexed for scoring
    only after the final model has generated target predictions.
    """
    training_config.validate()
    model_config.validate_input_shape(dataset.X.shape[1], dataset.X.shape[2])
    source_rows, target_rows = loso_indices(dataset.subjects, held_out_subject)
    X_source = dataset.X[source_rows]
    y_source = dataset.y[source_rows]
    source_subjects = dataset.subjects[source_rows]
    inner_train_rows, validation_rows = source_train_validation_split(
        source_subjects,
        y_source,
        validation_fraction=training_config.validation_subject_fraction,
        seed=stable_fold_seed(training_config.seed if training_config.split_seed is None else training_config.split_seed, dataset_name, held_out_subject),
    )
    source_train_subject_ids = np.unique(source_subjects[inner_train_rows])
    source_validation_subject_ids = np.unique(source_subjects[validation_rows])
    if np.intersect1d(source_train_subject_ids, source_validation_subject_ids).size:
        raise AssertionError("Source training and validation subjects overlap")
    if held_out_subject in set(source_train_subject_ids.tolist()) | set(source_validation_subject_ids.tolist()):
        raise AssertionError("Held-out subject entered an inner source partition")

    if progress_callback is not None:
        progress_callback(
            {
                "phase": "source_partition_ready",
                "source_train_subject_count": int(len(source_train_subject_ids)),
                "source_validation_subject_count": int(len(source_validation_subject_ids)),
                "source_train_trial_count": int(len(inner_train_rows)),
                "source_validation_trial_count": int(len(validation_rows)),
            }
        )

    # Epoch selection normalization sees source-training signals only.
    selection_mean, selection_scale = fit_channel_standardizer(X_source[inner_train_rows])
    X_train = apply_channel_standardizer(X_source[inner_train_rows], selection_mean, selection_scale)
    X_validation = apply_channel_standardizer(X_source[validation_rows], selection_mean, selection_scale)
    selection = _fit_select_epoch(
        X_train,
        y_source[inner_train_rows],
        X_validation,
        y_source[validation_rows],
        source_subjects[inner_train_rows],
        source_subjects[validation_rows],
        model_config,
        training_config,
        device,
        stable_fold_seed(training_config.seed, dataset_name, held_out_subject),
        progress_callback=progress_callback,
    )
    source_train_label_counts = _class_counts(y_source[inner_train_rows])
    source_validation_label_counts = _class_counts(y_source[validation_rows])
    del X_train, X_validation, selection_mean, selection_scale
    gc.collect()

    # Final refit uses every outer-source subject; target signals/labels remain untouched.
    final_mean, final_scale = fit_channel_standardizer(X_source)
    X_source_final = apply_channel_standardizer(X_source, final_mean, final_scale)
    final_model, final_refit_history = _fit_final_source_model(
        X_source_final,
        y_source,
        source_subjects,
        model_config,
        training_config,
        selection["selected_epoch_count"],
        device,
        stable_fold_seed(training_config.seed, dataset_name, held_out_subject),
        progress_callback=progress_callback,
    )
    # A final refit can behave differently from the inner selection model.
    # Measure its actual source fit before touching the target. This is a
    # diagnostic only: it does not select, retry, or replace the model.
    final_source_diagnostics = _validation_diagnostics(
        final_model,
        _loader(X_source_final, y_source, training_config.batch_size, False,
                stable_fold_seed(training_config.seed, dataset_name, held_out_subject) + 23),
        source_subjects, device,
        decision_threshold=float(selection["selected_decision_threshold"]),
    )
    del X_source_final, X_source, y_source, source_subjects
    gc.collect()

    # Target signals are transformed by source-only statistics; target labels are not supplied.
    X_target = apply_channel_standardizer(dataset.X[target_rows], final_mean, final_scale)
    if progress_callback is not None:
        progress_callback(
            {
                "phase": "target_inference_start",
                "target_trial_count": int(len(target_rows)),
            }
        )
    target_loader = _loader(
        X_target, None, training_config.batch_size, False,
        stable_fold_seed(training_config.seed, dataset_name, held_out_subject) + 19,
    )
    prediction_completed = False
    predictions, probabilities = _predict(
        final_model,
        target_loader,
        device,
        decision_threshold=float(selection["selected_decision_threshold"]),
    )
    prediction_completed = True
    del target_loader, X_target
    gc.collect()

    # Target labels are indexed for scoring only after model selection, refit,
    # and prediction. The archive itself was loaded earlier as a complete unit.
    y_target = dataset.y[target_rows]
    if progress_callback is not None:
        progress_callback(
            {
                "phase": "target_scoring",
                "target_trial_count": int(len(target_rows)),
            }
        )
    fold_metrics = subject_metrics(y_target, predictions)
    source_target_row_overlap = bool(np.intersect1d(source_rows, target_rows).size)
    target_subject_in_source = bool(
        held_out_subject in set(np.unique(dataset.subjects[source_rows]).tolist())
    )
    target_subject_in_validation = bool(held_out_subject in set(source_validation_subject_ids.tolist()))
    target_subject_in_selection_normalization = bool(
        held_out_subject in set(source_train_subject_ids.tolist())
    )
    target_subject_in_final_normalization = target_subject_in_source
    leakage_audit = {
        "held_out_subject": str(held_out_subject),
        "target_subject_in_outer_source": target_subject_in_source,
        "target_subject_in_source_validation": target_subject_in_validation,
        "target_subject_in_selection_normalization": target_subject_in_selection_normalization,
        "target_subject_in_final_normalization": target_subject_in_final_normalization,
        "target_trials_in_outer_source": source_target_row_overlap,
        "source_target_row_overlap": source_target_row_overlap,
        "target_used_for_model_selection": False,
        "target_used_for_training": False,
        "target_used_for_normalization_fit": False,
        "target_labels_loaded_with_input_archive": True,
        # The archive loader necessarily reads the label array alongside X,
        # but this explicitly distinguishes loading from any pre-scoring use.
        "target_labels_loaded_but_not_consumed_before_scoring": True,
        "target_labels_used_for_training_selection_or_inference": False,
        "target_labels_indexed_for_scoring_after_prediction": prediction_completed,
        "source_training_subject_count_for_selection_normalization": int(len(source_train_subject_ids)),
        "outer_source_subject_count_for_final_normalization": int(len(np.unique(dataset.subjects[source_rows]))),
        "source_training_rows_for_selection_normalization": int(len(inner_train_rows)),
        "outer_source_rows_for_final_training": int(len(source_rows)),
        "target_rows_for_scoring": int(len(target_rows)),
    }
    if any(
        leakage_audit[key]
        for key in (
            "target_subject_in_outer_source",
            "target_subject_in_source_validation",
            "target_subject_in_selection_normalization",
            "target_subject_in_final_normalization",
            "target_trials_in_outer_source",
            "source_target_row_overlap",
            "target_used_for_model_selection",
            "target_used_for_training",
            "target_used_for_normalization_fit",
        )
    ):
        raise AssertionError("Source-only leakage audit failed")
    row_leakage_audit = leakage_audit
    row: dict[str, Any] = {
        "dataset": dataset_name,
        "held_out_subject": str(held_out_subject),
        "n_target_trials": int(len(target_rows)),
        "n_outer_source_subjects": int(len(np.unique(dataset.subjects[source_rows]))),
        "n_source_train_subjects_for_epoch_selection": int(len(source_train_subject_ids)),
        "n_source_validation_subjects": int(len(source_validation_subject_ids)),
        "source_train_label_counts_for_epoch_selection": source_train_label_counts,
        "source_validation_label_counts_for_epoch_selection": source_validation_label_counts,
        "selected_epoch_count": selection["selected_epoch_count"],
        "selected_decision_threshold": float(selection["selected_decision_threshold"]),
        "epochs_observed_for_selection": selection["epochs_observed"],
        "best_source_validation_diagnostics": selection["best_source_validation_diagnostics"],
        "best_source_training_diagnostics": selection["best_source_training_diagnostics"],
        "source_validation_selection_history": selection["selection_history"],
        "final_source_refit_history": final_refit_history,
        "final_source_training_diagnostics": final_source_diagnostics,
        "epoch_selection_rule": selection["epoch_selection_rule"],
        "maximum_observed_source_validation_macro_balanced_accuracy": selection["maximum_observed_source_validation_macro_balanced_accuracy"],
        "epoch_selection_tolerance": selection["epoch_selection_tolerance"],
        "leakage_audit": row_leakage_audit,
        **fold_metrics,
    }
    row["target_prediction_class_counts"] = _class_counts(y_target, predictions)
    row["target_probability_diagnostics"] = _probability_diagnostics(
        probabilities,
        decision_threshold=float(selection["selected_decision_threshold"]),
    )
    if dataset.sessions is None:
        row["target_session_count"] = None
        row["target_session_metrics"] = None
    else:
        target_sessions = dataset.sessions[target_rows]
        row["target_session_count"] = int(np.unique(target_sessions).size)
        row["target_session_metrics"] = {}
        for session_id in np.unique(target_sessions):
            session_mask = target_sessions == session_id
            metrics = subject_metrics(y_target[session_mask], predictions[session_mask])
            if not metrics["class_coverage_complete"]:
                raise ValueError(
                    f"Target participant {held_out_subject!r} session {session_id!r} lacks a class"
                )
            row["target_session_metrics"][str(session_id)] = metrics
    checkpoint = {
        "model_state_dict": {key: value.detach().cpu() for key, value in final_model.state_dict().items()},
        "model_config": final_model.export_config(),
        "normalization_mean": final_mean,
        "normalization_scale": final_scale,
        "sampling_rate_hz": int(dataset.sampling_rate_hz),
        "channel_names": dataset.channel_names.astype(str).tolist(),
        "dataset_name": dataset_name,
        "held_out_subject": str(held_out_subject),
        "source_subject_ids": [str(value) for value in np.unique(dataset.subjects[source_rows])],
        "seed": stable_fold_seed(training_config.seed, dataset_name, held_out_subject),
        "selected_epoch_count": selection["selected_epoch_count"],
        "training_config": asdict(training_config),
        "source_validation_selection": selection,
        "final_source_refit_history": final_refit_history,
        "final_source_training_diagnostics": final_source_diagnostics,
        "leakage_audit": row_leakage_audit,
        "warning": "Research model checkpoint; not a clinical diagnostic device.",
    }
    prediction_artifact = {
        "y_true": np.asarray(y_target, dtype=np.int64),
        "y_pred": np.asarray(predictions, dtype=np.int64),
        "probabilities": np.asarray(probabilities, dtype=np.float32),
        "sessions": (
            np.asarray(dataset.sessions[target_rows])
            if dataset.sessions is not None
            else np.asarray([], dtype=np.int64)
        ),
        "target_row_indices": np.asarray(target_rows, dtype=np.int64),
        "held_out_subject": np.asarray(str(held_out_subject)),
        "dataset": np.asarray(dataset_name),
        "decision_threshold": np.asarray(float(selection["selected_decision_threshold"]), dtype=np.float32),
    }
    del final_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row, checkpoint, prediction_artifact
