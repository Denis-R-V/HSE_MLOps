"""Стадии DVC. Одно Hydra-приложение, стадия выбирается ключом конфига.

uv run python -m churn.pipeline stage=prepare
uv run python -m churn.pipeline stage=train model=logreg
"""

import json
import logging

import hydra
import joblib
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from sklearn.pipeline import make_pipeline

from churn import data, features, model

log = logging.getLogger(__name__)


def prepare(cfg):
    df = data.generate(**cfg.data)
    _write_csv(df, cfg.paths.raw)
    train, test = data.split(df, cfg.split.test_size, cfg.split.seed)
    _write_parquet(train, cfg.paths.train)
    _write_parquet(test, cfg.paths.test)
    log.info("train=%d test=%d отток=%.3f", len(train), len(test), df[data.TARGET].mean())


def featurize(cfg):
    # Препроцессор обучается ТОЛЬКО на train: fit_transform на train,
    # transform на test. Иначе статистики теста протекают в обучение.
    x_tr, y_tr = features.xy(features.add_ratios(pd.read_parquet(cfg.paths.train)))
    x_te, y_te = features.xy(features.add_ratios(pd.read_parquet(cfg.paths.test)))
    pre = features.preprocessor(x_tr, **cfg.features)
    out = _mkdir(cfg.paths.processed)
    np.savez_compressed(out / "train.npz", x=pre.fit_transform(x_tr), y=y_tr)
    np.savez_compressed(out / "test.npz", x=pre.transform(x_te), y=y_te)
    model.write(out / "feature_names.json", [str(n) for n in pre.get_feature_names_out()])
    joblib.dump(pre, _mkdir(cfg.paths.preprocessor, parent=True))
    log.info("признаков после кодирования: %d", len(pre.get_feature_names_out()))


def train(cfg):
    x, y = _load(cfg.paths.processed, "train")
    est = instantiate(cfg.model.estimator, _convert_="partial")
    log.info("модель: %s", est)
    raw_x, raw_y = features.xy(features.add_ratios(pd.read_parquet(cfg.paths.train)))
    cv_est = make_pipeline(features.preprocessor(raw_x, **cfg.features), est)
    model.write("metrics/cv.json", model.cross_validate(cv_est, raw_x, raw_y, cfg.train.folds))
    est.fit(x, y)
    joblib.dump(est, _mkdir(cfg.paths.model, parent=True))
    model.write("models/model_config.json", OmegaConf.to_container(cfg, resolve=True))


def evaluate(cfg):
    x, y = _load(cfg.paths.processed, "test")
    est = joblib.load(cfg.paths.model)
    proba = est.predict_proba(x)[:, 1]
    from pathlib import Path

    trained_cfg = json.loads(Path("models/model_config.json").read_text(encoding="utf-8"))
    m = model.metrics(y, proba, cfg.eval.threshold) | {"model_name": trained_cfg["model"]["name"]}
    model.write(cfg.paths.metrics, m)
    model.write(f"{cfg.paths.plots}/roc.json", model.roc_points(y, proba))
    names = pd.read_json(f"{cfg.paths.processed}/feature_names.json")[0].tolist()
    model.write(f"{cfg.paths.plots}/importance.json", model.importances(est, names, x, y))
    model.confusion_png(m, f"{cfg.paths.plots}/confusion.png")
    log.info("ROC-AUC=%.4f PR-AUC=%.4f", m["roc_auc"], m["pr_auc"])


STAGES = {"prepare": prepare, "featurize": featurize, "train": train, "evaluate": evaluate}


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=cfg.log_level, format="%(levelname)s %(name)s | %(message)s")
    logging.getLogger().setLevel(cfg.log_level)
    np.random.seed(cfg.seed)
    STAGES[cfg.stage](cfg)


def _load(processed, name):
    d = np.load(f"{processed}/{name}.npz")
    return d["x"], d["y"]


def _mkdir(path, parent=False):
    from pathlib import Path

    p = Path(path)
    (p.parent if parent else p).mkdir(parents=True, exist_ok=True)
    return p


def _write_csv(df, path):
    df.to_csv(_mkdir(path, parent=True), index=False)


def _write_parquet(df, path):
    df.to_parquet(_mkdir(path, parent=True), index=False)


if __name__ == "__main__":
    main()
