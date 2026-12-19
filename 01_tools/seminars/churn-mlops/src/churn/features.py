"""Препроцессор признаков.

Правило: весь препроцессинг живёт внутри одного sklearn-объекта, который
сериализуется. Никаких «а перед инференсом не забудь поделить на 100».
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL, TARGET


def add_ratios(df):
    """Инженерные признаки-отношения. Возвращает НОВЫЙ датафрейм.

    Мутация входа нарушает контракт функции и делает тесты зависимыми от
    порядка вызовов, поэтому copy() здесь не педантизм.
    """
    df = df.copy()
    months = df.tenure_months.clip(lower=1)
    df["charges_per_month"] = df.total_charges / months
    df["calls_per_year"] = df.support_calls * 12 / months
    return df


def xy(df):
    """Отделить признаки от целевой и выкинуть идентификатор.

    customer_id обязан уйти: при неаккуратном one-hot он превратится
    в двадцать тысяч колонок и в утечку.
    """
    return df.drop(columns=[TARGET, "customer_id"], errors="ignore"), df[TARGET].to_numpy()


def preprocessor(x: pd.DataFrame, scale=True, min_frequency=0.01):
    """ColumnTransformer под конкретный набор колонок."""
    cat = [c for c in CATEGORICAL if c in x.columns]
    num = [c for c in x.columns if c not in cat]
    num_steps = [SimpleImputer(strategy="median")] + ([StandardScaler()] if scale else [])
    return ColumnTransformer(
        [
            ("num", make_pipeline(*num_steps), num),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    # infrequent_if_exist — чтобы новый тариф из прода
                    # не ронял инференс исключением.
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=min_frequency,
                        sparse_output=False,
                    ),
                ),
                cat,
            ),
        ]
    )
