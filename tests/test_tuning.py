"""Recherche d'hyperparamètres : espace de recherche, config, petite étude Optuna."""
import json

import pytest

from conftest import TINY
from collaborative_learning.tuning.space import decode_params, validate_space
from collaborative_learning.utils.config import HyperparamSearchConfig, load_config

optuna = pytest.importorskip("optuna")


def test_shipped_config_loads():
    cfg = load_config(HyperparamSearchConfig, "configs/hyperparameter_search.yaml")
    assert cfg.direction == "maximize"


def test_space_errors_are_reported():
    errors = validate_space({"learning_rate": {"type": "float", "low": 0, "high": 1},
                             "lr": {"type": "float", "low": 0.0, "high": 1.0, "log": True},
                             "optimizer": {"type": "categorical"}}, ["lr", "optimizer"])
    assert len(errors) == 3


def test_unknown_search_key_refused():
    with pytest.raises(SystemExit, match="learning_rate"):
        load_config(HyperparamSearchConfig, overrides={"search_space": {
            "learning_rate": {"type": "float", "low": 1e-3, "high": 1e-1}}})


def test_suggest_and_decode_dict_choices():
    from collaborative_learning.tuning.space import suggest
    space = {"lr": {"type": "float", "low": 1e-3, "high": 1e-1, "log": True},
             "optimizer_kwargs": {"type": "categorical", "choices": [None, {"global_clipnorm": 1.0}]}}
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen = set()
    for _ in range(10):
        trial = study.ask()
        params = suggest(trial, space)
        assert 1e-3 <= params["lr"] <= 1e-1
        seen.add(json.dumps(params["optimizer_kwargs"]))
        study.tell(trial, 0.0)
    assert seen == {"null", '{"global_clipnorm": 1.0}'}
    assert decode_params({"optimizer_kwargs": '{"global_clipnorm": 1.0}'}) == {"optimizer_kwargs": {"global_clipnorm": 1.0}}


def test_tiny_study_runs_and_exports(tmp_path, tiny_data):
    from collaborative_learning.tuning.study import create_study, export_results
    from experiments.hyperparameter_search import make_objective

    cfg = load_config(HyperparamSearchConfig, overrides={
        "arch": TINY["archs"], "epochs": 2, "batch_size": 16, "warmup_epochs": 0,
        "augment": False, "jit": False, "pruner": "none",
        "search_space": {"lr": {"type": "float", "low": 1e-3, "high": 1e-1, "log": True}}})
    study = create_study(str(tmp_path), "t", cfg.direction, "random", cfg.pruner, 0, 1, cfg.epochs)
    study.optimize(make_objective(tiny_data, cfg, str(tmp_path), 0), n_trials=2)
    summary = export_results(study, str(tmp_path), cfg.to_dict(), decode_params)
    assert summary["n_trials"] == 2 and "lr" in summary["best_params"]
    assert (tmp_path / "trials.csv").exists() and (tmp_path / "best.json").exists()
    # une 2e étude sur le même dossier reprend les essais
    again = create_study(str(tmp_path), "t", cfg.direction, "random", cfg.pruner, 1, 1, cfg.epochs)
    assert len(again.trials) == 2


def test_best_params_become_tuned_params(tmp_path):
    from collaborative_learning.utils.config import CollaborationConfig
    from experiments.hyperparameter_search import tuned_params

    cfg = load_config(HyperparamSearchConfig, overrides={"dataset": "fashion_mnist", "arch": "resnet32"})
    best = {"lr": 0.004, "optimizer": "adamw", "weight_decay": 1e-4}
    values = tuned_params(cfg, best)
    assert "dataset" not in values and "arch" not in values and values["lr"] == 0.004
    tuned = load_config(CollaborationConfig, overrides={**values, "num_agents": 3, "dataset": "fashion_mnist"})
    assert (tuned.lr, tuned.optimizer, tuned.weight_decay) == (0.004, "adamw", 1e-4)


def test_search_is_on_one_model():
    cfg = load_config(HyperparamSearchConfig, "configs/hyperparameter_search.yaml")
    assert not hasattr(cfg, "alpha") and cfg.num_agents == 1
    assert cfg.run_name() == "hyperparameter_search/fashion_mnist/resnet20"
    with pytest.raises(SystemExit, match="alpha"):
        load_config(HyperparamSearchConfig, overrides={"search_space": {"alpha": {"type": "float", "low": 0, "high": 1}}})


def test_finished_search_is_not_redone(tmp_path, tiny_data, monkeypatch):
    """Relancer un worker : l'étude est complétée jusqu'à n_workers x n_trials essais, pas au-delà."""
    from experiments import common
    from experiments.hyperparameter_search import HyperparameterSearch
    monkeypatch.setattr(common, "load_dataset", lambda *a, **k: dict(tiny_data))
    cfg = load_config(HyperparamSearchConfig, overrides={
        "arch": TINY["archs"], "epochs": 1, "batch_size": 16, "warmup_epochs": 0, "augment": False, "jit": False,
        "pruner": "none", "n_workers": 1, "n_trials": 2,
        "search_space": {"lr": {"type": "float", "low": 1e-3, "high": 1e-1, "log": True}}})
    search = HyperparameterSearch()
    run_dir = str(tmp_path / "search")
    for _ in range(2):                                      # 2e lancement : budget atteint, rien de plus
        search.execute(cfg, run_dir, task_index=0, cpu=True, verbose=0)
    assert len(search.study(cfg, run_dir, 0).trials) == 2
    assert (tmp_path / "search" / "tuned_params.yaml").exists()


def test_tuned_params_written_only_when_budget_reached(tmp_path, tiny_data, monkeypatch):
    """Pendant la recherche, pas de tuned_params.yaml provisoire ; un essai divergé est écarté (PRUNED)."""
    import optuna
    from experiments import common
    from experiments import hyperparameter_search as hs
    monkeypatch.setattr(common, "load_dataset", lambda *a, **k: dict(tiny_data))
    real = hs.run_single_reference
    calls = []

    def fake(data, **kw):
        calls.append(1)
        if len(calls) == 1:
            return {"diverged": True, "diverged_epoch": 1, "history": {}}
        return real(data, **kw)

    monkeypatch.setattr(hs, "run_single_reference", fake)
    cfg = load_config(HyperparamSearchConfig, overrides={
        "arch": TINY["archs"], "epochs": 1, "batch_size": 16, "warmup_epochs": 0, "augment": False, "jit": False,
        "pruner": "none", "n_workers": 2, "n_trials": 2,
        "search_space": {"lr": {"type": "float", "low": 1e-3, "high": 1e-1, "log": True}}})
    search = hs.HyperparameterSearch()
    run_dir = str(tmp_path / "search")
    search.execute(cfg, run_dir, task_index=0, cpu=True, verbose=0)   # 2 essais sur 4
    assert not (tmp_path / "search" / "tuned_params.yaml").exists()
    states = [t.state for t in search.study(cfg, run_dir, 0).trials]
    assert states[0] == optuna.trial.TrialState.PRUNED
    search.execute(cfg, run_dir, task_index=1, cpu=True, verbose=0)   # budget atteint
    assert (tmp_path / "search" / "tuned_params.yaml").exists()
