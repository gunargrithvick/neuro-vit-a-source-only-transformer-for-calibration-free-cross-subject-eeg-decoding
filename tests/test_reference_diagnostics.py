import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from neurovit.model import NeuroViT, NeuroViTConfig
from neurovit.reference_augmentation import Fold
from neurovit.reference_data import car, sha_file, write_json
from neurovit.reference_study import array_digest, model_state, normalizer, state_digest


def test_source_only_diagnostics_and_repeatable_synthetic_fixture(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(project / 'scripts'))
    from reference_diagnostics import diagnose_source_fit, parity_fixture
    from run_reference_study import ensure_source_diagnostics

    config = json.loads((project / 'configs/reference_amplitude_mixing.json').read_bytes())
    signals = car(np.random.default_rng(42).normal(size=(8, 3, 512)))
    labels = np.tile([0, 1], 4)
    subjects = np.repeat(np.arange(1, 5), 2)
    rows = tuple(dict(uid=[i], subject=int(s), label=int(y)) for i, (s, y) in enumerate(zip(subjects, labels)))

    class SourceSignals:
        def __getitem__(self, idx):
            assert all(i < 6 for i in idx), 'Diagnostic read held-out waveforms'
            return signals[idx]

    def source_labels(idx):
        assert all(i < 6 for i in idx), 'Diagnostic read held-out labels'
        return labels[idx]

    data = SimpleNamespace(X=SourceSignals(), rows=rows, subjects=subjects, labels=source_labels)
    study = SimpleNamespace(load_dataset=lambda name: data, config=config, device=torch.device('cpu'),
                            folder=lambda fold, seed: tmp_path, conditions=lambda fold: ['real_car'])
    fold = Fold('synthetic', 1, 4, (1, 2), (3,), (4,), .025)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        state = model_state(NeuroViT(NeuroViTConfig()))
        torch.save(state, tmp_path / 'real_car.pt')
        report = dict(fold={'dataset': 'synthetic'}, training={'real_car': dict(
            normalizer_sha256=array_digest(*normalizer(signals[:4])), checkpoint_sha256=state_digest(state),
            selected_epoch=1, history=[{'epoch': 1}])})
        write_json(tmp_path / 'report.json', report)
        diagnose_source_fit(study, fold, 42, report)
        diag = json.loads((tmp_path / 'source_diagnostics.json').read_bytes())
        assert diag['report_sha256'] == sha_file(tmp_path / 'report.json')
        assert set(diag['conditions']['real_car']['source_train_panel']['participants']) == {'1', '2'}
        validation = diag['conditions']['real_car']['source_validation']
        assert set(validation['participants']) == {'3'}
        assert sum(validation['overall']['predicted_counts']) == 2
        study.jobs = [(fold, 42)]
        study.verified = lambda checked_fold, checked_seed: report
        (tmp_path / 'source_diagnostics.json').unlink()
        repaired = ensure_source_diagnostics(study)
        assert repaired == [tmp_path / 'source_diagnostics.json']
        assert parity_fixture(config, study.device) == parity_fixture(config, study.device)
    finally:
        torch.set_num_threads(threads)
