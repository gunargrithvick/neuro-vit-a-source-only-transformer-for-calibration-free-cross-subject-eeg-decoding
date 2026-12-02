import numpy as np

from neurovit.protocol import (
    apply_channel_standardizer,
    fit_channel_standardizer,
    loso_indices,
    select_evaluation_subjects,
    source_train_validation_split,
)


def test_loso_indices_exclude_target_using_subject_ids_only():
    subjects = np.repeat(np.arange(4), 3)
    source, target = loso_indices(subjects, 2)
    assert set(subjects[source]) == {0, 1, 3}
    assert set(subjects[target]) == {2}
    assert len(source) + len(target) == len(subjects)


def test_evaluation_subject_selection_is_stable_and_ignores_input_order():
    subject_ids = np.arange(1, 22)
    selected = select_evaluation_subjects(subject_ids, count=11, seed=42)
    reordered = select_evaluation_subjects(subject_ids[::-1], count=11, seed=42)
    assert selected == reordered
    assert len(selected) == 11
    assert len(set(selected)) == 11
    assert set(selected).issubset(set(subject_ids.tolist()))


def test_evaluation_subject_selection_rejects_impossible_count():
    with np.testing.assert_raises_regex(ValueError, "only 2 are available"):
        select_evaluation_subjects(np.array([1, 2]), count=3, seed=42)


def test_source_validation_split_holds_out_whole_subjects():
    subjects = np.repeat(np.arange(5), 4)
    labels = np.tile(np.array([0, 0, 1, 1]), 5)
    train, validation = source_train_validation_split(subjects, labels, 0.2, seed=7)
    assert not set(subjects[train]).intersection(set(subjects[validation]))
    assert set(np.unique(labels[train])) == {0, 1}
    assert set(np.unique(labels[validation])) == {0, 1}
    assert len(np.unique(subjects[validation])) == 1


def test_standardizer_fits_on_only_the_array_it_receives():
    source = np.ones((4, 2, 8), dtype=np.float32)
    source[:, 0, :] *= 3
    target = np.full((1, 2, 8), 999, dtype=np.float32)
    mean, scale = fit_channel_standardizer(source)
    transformed_target = apply_channel_standardizer(target, mean, scale)
    assert np.allclose(mean.reshape(-1), [3, 1])
    assert np.isfinite(transformed_target).all()
    assert transformed_target.max() > 900
