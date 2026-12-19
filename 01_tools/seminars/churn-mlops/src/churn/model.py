"""Обучение, метрики, графики.

Функции принимают уже созданный эстиматор и матрицы. Про Hydra и YAML они
не знают — это работа pipeline.py.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score


def cross_validate(est, x, y, folds=5, scoring="roc_auc"):
    """cross_val_score клонирует эстиматор, поэтому est остаётся необученным."""
    s = cross_val_score(est, x, y, cv=folds, scoring=scoring, n_jobs=2)
    return {f"cv_{scoring}_mean": float(s.mean()), f"cv_{scoring}_std": float(s.std())}


def metrics(y, proba, threshold=0.5):
    """Метрики бинарной классификации.

    Приводим метрики к встроенным типам Python для переносимой JSON-записи.
    """
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, proba)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def roc_points(y, proba, max_points=200):
    """Точки ROC для `dvc plots` — список словарей, прореженный до max_points."""
    fpr, tpr, _ = roc_curve(y, proba)
    idx = np.linspace(0, len(fpr) - 1, min(max_points, len(fpr))).astype(int)
    return [{"fpr": float(fpr[i]), "tpr": float(tpr[i])} for i in idx]


def importances(est, names, x=None, y=None, top_k=20, seed=42):
    """Важности признаков: из модели, а иначе перестановочные.

    Третья ветка не для красоты: HistGradientBoostingClassifier не отдаёт
    feature_importances_, и без неё стадия DVC упала бы с «output does not
    exist». Артефакт стадии обязан создаваться всегда.
    """
    if hasattr(est, "feature_importances_"):
        v = np.asarray(est.feature_importances_, float)
    elif hasattr(est, "coef_"):
        v = np.abs(np.asarray(est.coef_, float)).ravel()
    else:
        v = permutation_importance(
            est, x, y, n_repeats=5, random_state=seed, scoring="roc_auc", n_jobs=2
        )["importances_mean"]
    order = np.argsort(v)[::-1][:top_k]
    return [{"feature": names[i], "importance": float(v[i])} for i in order]


def confusion_png(m, path):
    """Матрица ошибок в PNG."""
    import matplotlib

    matplotlib.use("Agg")  # обязательно ДО импорта pyplot: дисплея нет
    import matplotlib.pyplot as plt

    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6), dpi=140)
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", fontsize=13)
    ax.set_xticks([0, 1], ["не ушёл", "ушёл"])
    ax.set_yticks([0, 1], ["не ушёл", "ушёл"])
    ax.set_xlabel("предсказание")
    ax.set_ylabel("истина")
    fig.tight_layout()
    write(path, fig)
    plt.close(fig)


def write(path, obj):
    """Записать JSON или matplotlib-фигуру, создав директории."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "savefig"):
        obj.savefig(p)
    else:
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p
