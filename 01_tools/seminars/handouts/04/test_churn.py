"""Тесты контрактов, а не качества модели."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import ConfigCompositionException
from hydra.utils import instantiate

from churn import data, features, model

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")


@pytest.fixture(scope="session")
def raw():
    return data.generate(n_rows=800, seed=1)


def test_deterministic():
    """Одинаковый seed воспроизводит значения сгенерированных данных."""
    assert data.generate(n_rows=200, seed=7).equals(data.generate(n_rows=200, seed=7))


def test_churn_rate(raw):
    # допуск ~3 стандартные ошибки доли на 800 наблюдениях
    assert raw[data.TARGET].mean() == pytest.approx(0.22, abs=0.05)


def test_no_leakage(raw):
    tr, te = data.split(raw)
    assert set(tr.customer_id) & set(te.customer_id) == set()


def test_stratified(raw):
    tr, te = data.split(raw)
    assert tr[data.TARGET].mean() == pytest.approx(te[data.TARGET].mean(), abs=0.02)


def test_add_ratios_does_not_mutate(raw):
    cols = raw.columns.tolist()
    features.add_ratios(raw)
    assert raw.columns.tolist() == cols


def test_no_nans_after_preprocessor(raw):
    x, _ = features.xy(features.add_ratios(raw))
    assert not np.isnan(features.preprocessor(x).fit_transform(x)).any()


def test_unseen_category(raw):
    """Маркетинг завёл новый тариф. Инференс обязан это пережить."""
    tr, te = data.split(raw)
    x_tr, _ = features.xy(features.add_ratios(tr))
    x_te, _ = features.xy(features.add_ratios(te))
    x_te = x_te.copy()
    x_te.iloc[0, x_te.columns.get_loc("tariff")] = "тариф_которого_не_было"
    pre = features.preprocessor(x_tr).fit(x_tr)
    assert pre.transform(x_te).shape == (len(x_te), pre.transform(x_tr).shape[1])


def test_perfect_prediction():
    m = model.metrics(np.array([0, 0, 1, 1]), np.array([0.01, 0.02, 0.98, 0.99]))
    assert m["roc_auc"] == 1.0 and m["fp"] == 0 and m["fn"] == 0


def cfg(*overrides):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=CONFIGS):
        return compose(config_name="config", overrides=list(overrides))


@pytest.mark.parametrize("name", ["logreg", "random_forest", "gradient_boosting"])
def test_every_model_instantiates(name):
    """Ловит опечатку в _target_ и неверное имя гиперпараметра за секунду."""
    est = instantiate(cfg(f"model={name}").model.estimator, _convert_="partial")
    assert hasattr(est, "fit")


def test_config_groups_match_function_signatures():
    """cfg.data распаковывается в generate(**cfg.data) — имена обязаны совпадать."""
    assert data.generate(**cfg("data=small").data).shape[0] == 2000


def test_typo_in_key_fails_at_composition():
    with pytest.raises(ConfigCompositionException):
        cfg("split.tets_size=0.3")


def test_paths_are_relative():
    assert not any(str(v).startswith("/") for v in cfg().paths.values())


@pytest.mark.parametrize("name", ["default", "minimal"])
def test_every_feature_group_fits(raw, name):
    x, _ = features.xy(features.add_ratios(raw))
    matrix = features.preprocessor(x, **cfg(f"features={name}").features).fit_transform(x)
    assert matrix.shape[0] == len(raw)
    assert np.isfinite(matrix).all()


def test_identifier_and_target_are_excluded(raw):
    x, y = features.xy(raw)
    assert "customer_id" not in x and data.TARGET not in x
    assert len(y) == len(x)


def test_small_pipeline_and_cv_contract(tmp_path, monkeypatch):
    from sklearn.pipeline import Pipeline

    from churn import pipeline

    c = cfg("data=small", "data.n_rows=300", "model=logreg", "train.folds=2")
    seen = []
    original_cv = model.cross_validate

    def checked_cv(est, x, y, folds):
        assert isinstance(est, Pipeline)
        assert "tariff" in x.columns
        assert not hasattr(est.steps[0][1], "transformers_")
        seen.append(len(x))
        return original_cv(est, x, y, folds)

    monkeypatch.setattr(model, "cross_validate", checked_cv)
    monkeypatch.chdir(tmp_path)
    pipeline.prepare(c)
    pipeline.featurize(c)
    pipeline.train(c)
    pipeline.evaluate(c)
    assert seen == [240]
    import json

    metrics = json.loads(Path(c.paths.metrics).read_text())
    assert metrics["model_name"] == "logreg"
    assert metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == 60
    assert (Path(c.paths.plots) / "confusion.png").exists()
