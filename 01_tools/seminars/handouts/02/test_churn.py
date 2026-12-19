"""Тесты контрактов, а не качества модели."""

from pathlib import Path

import numpy as np
import pytest

from churn import data, features, model

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")


@pytest.fixture(scope="session")
def raw():
    return data.generate(n_rows=800, seed=1)


def test_deterministic():
    """Без этого свойства не работает кеш DVC: хеш выхода менялся бы всегда."""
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
