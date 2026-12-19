"""Генерация сырого датасета и разбиение на train/test.

Синтетика, а не настоящая выгрузка, по трём причинам: семинар работает
без внешнего датасета, результат воспроизводим по сиду,
и в данных ровно те болячки, которые мы лечим в препроцессоре, — пропуски,
разные масштабы, длинный хвост категорий, дисбаланс классов.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "churn"
CATEGORICAL = ["tariff", "region", "device"]

# Категория -> её вклад в логит оттока. Так мы точно знаем, что сигнал есть,
# и знаем его силу: удобно, когда надо объяснить, почему AUC именно такой.
_TARIFF = {"basic": 0.55, "standard": 0.0, "premium": -0.45, "corporate": -0.8, "legacy": 1.2}
_DEVICE = {"android": 0.0, "ios": -0.15, "feature_phone": 0.6, "router_only": 0.35}
_REGIONS = ["central", "north_west", "volga", "siberia", "south", "far_east"]


def generate(n_rows=20_000, churn_rate=0.22, missing_rate=0.03, noise=1.0, seed=20240901):
    """Собрать датафрейм «свежая выгрузка по абонентам»."""
    rng = np.random.default_rng(seed)
    n = n_rows
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:07d}" for i in range(n)],
            "tenure_months": rng.integers(1, 96, n),
            "monthly_charges": np.round(rng.gamma(4.0, 180.0, n), 2),
            "support_calls": rng.poisson(0.8, n),
            "tariff": rng.choice(list(_TARIFF), n, p=[0.38, 0.31, 0.18, 0.10, 0.03]),
            "region": rng.choice(_REGIONS, n, p=[0.34, 0.17, 0.19, 0.13, 0.12, 0.05]),
            "device": rng.choice(list(_DEVICE), n, p=[0.55, 0.33, 0.07, 0.05]),
        }
    )
    df["total_charges"] = np.round(
        df.monthly_charges * df.tenure_months * rng.uniform(0.85, 1.15, n), 2
    )
    # Три числовых признака в разных масштабах: без масштабирования логрег
    # на таких данных заметно проседает — это видно на семинаре.
    for j, scale in enumerate((1.0, 10.0, 100.0)):
        df[f"feature_{j}"] = rng.normal(size=n) * scale

    z = (
        0.9 * _z(df.support_calls)
        - 1.1 * _z(df.tenure_months)
        + 0.7 * _z(df.monthly_charges)
        + df.tariff.map(_TARIFF)
        + df.device.map(_DEVICE)
        + 0.45 * df.feature_0
        + noise * rng.normal(size=n)
    ).to_numpy()
    df[TARGET] = (rng.uniform(size=n) < _sigmoid(z - _intercept(z, churn_rate))).astype(int)

    # Реальные выгрузки не бывают полными.
    for col in ("total_charges", "device", "feature_2"):
        df.loc[rng.uniform(size=n) < missing_rate, col] = np.nan
    return df


def split(df, test_size=0.2, seed=42):
    """Разбить на train/test со стратификацией по целевой."""
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=df[TARGET])


def _z(s):
    return (s - s.mean()) / (s.std() + 1e-9)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _intercept(z, target_rate, tol=1e-4):
    """Сдвиг b, при котором mean(sigmoid(z - b)) == target_rate.

    Наивный `quantile(z, 1 - rate)` даёт смещение: сигмоида сглаживает
    распределение и средняя вероятность оказывается выше доли точек над
    порогом. Функция от b монотонна, поэтому хватает дихотомии.
    """
    lo, hi = z.min() - 10, z.max() + 10
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(z - mid).mean() > target_rate:
            lo = mid
        else:
            hi = mid
        if abs(hi - lo) < tol:
            break
    return (lo + hi) / 2
