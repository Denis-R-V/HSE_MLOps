import hashlib
import json
import math
import os
import re
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

FEATURES = ["age", "tenure_months", "monthly_spend", "support_tickets_30d"]
LIMITS = [(18, 100), (0, 240), (0, 10000), (0, 100)]
ARTIFACTS = Path(os.environ.get("BATCH_ARTIFACTS", "/opt/airflow/include/artifacts"))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(content):
    return hashlib.sha256(content).hexdigest()


def save(value):
    content = canonical(value)
    sha = digest(content)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ARTIFACTS, delete=False) as file:
        file.write(content)
        temporary = Path(file.name)
    temporary.replace(ARTIFACTS / f"{sha}.json")
    return {"sha256": sha}


def read(ref):
    sha = ref["sha256"]
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("Invalid artifact reference")
    content = (ARTIFACTS / f"{sha}.json").read_bytes()
    if digest(content) != sha:
        raise ValueError("Artifact checksum mismatch")
    return json.loads(content)


def business_date(explicit, interval_start):
    if explicit:
        return date.fromisoformat(explicit).isoformat()
    if interval_start is None:
        raise ValueError("business_date is required without a data interval")
    return interval_start.in_timezone("Europe/Moscow").to_date_string()


def validate_rows(rows, day):
    
    if not isinstance(rows, list) or not rows:
        raise ValueError("Должен быть непустой список")

    customer_ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Каждая строка должна быть словарем")
    
        if not isinstance(row["customer_id"], str) or not row['customer_id']:
            raise ValueError(f"customer_id должен быть непустой строкой, получено: {row['customer_id']}")

        if row['customer_id'] in customer_ids:
            raise ValueError(f"Повторяющиеся customer_id в одном ответе источника: {row['customer_id']}")
        
        customer_ids.add(row["customer_id"])

        if row["business_date"] != day:
            raise ValueError(f"Заказ из другого дня: {row['business_date']}")

        for feature, (val_min, val_max) in zip(FEATURES, LIMITS):
            val = row[feature]

            if type(val) not in (int, float):
                raise ValueError(f"Признак {feature} может быть только числовым: {row['customer_id']}")

            if not (val_min <= val <= val_max and math.isfinite(val)):
                raise ValueError(f"Значение {feature} должно быть от {val_min} до {val_max}: {row['customer_id']}")
        
    return rows


def validate_model(model):
    if model["feature_names"] != FEATURES:
        raise ValueError("Feature order mismatch")
    for field in ("mean", "scale", "weights"):
        if len(model[field]) != len(FEATURES):
            raise ValueError("Model dimensions mismatch")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in model[field]):
            raise ValueError("Invalid model coefficient")
    if any(v <= 0 for v in model["scale"]) or type(model["bias"]) not in (int, float) or not math.isfinite(model["bias"]):
        raise ValueError("Invalid model scale or bias")


def predict(rows, model):
    validate_model(model)
    matrix = np.asarray([[row[name] for name in FEATURES] for row in rows], dtype=np.float64)
    normalized = (matrix - np.asarray(model["mean"])) / np.asarray(model["scale"])
    logits = normalized @ np.asarray(model["weights"]) + model["bias"]
    scores = np.round(1 / (1 + np.exp(-np.clip(logits, -700, 700))), 8)
    return [{"customer_id": row["customer_id"], "score": float(score), "label": int(score >= 0.5)}
            for row, score in zip(rows, scores)]


def infer_batches(rows, model, batch_size):
    if type(batch_size) is not int or not 1 <= batch_size <= 1000:
        raise ValueError("batch_size должен быть целым от 1 до 1000")

    predictions = []
    for batch_idx, start in enumerate(range(0, len(rows), batch_size), start=1):
        batch = rows[start:start+batch_size]
        print(f"Batch {batch_idx}: {len(batch)} строк")
        predictions.extend(predict(batch, model))

    return predictions


def validate_predictions(predictions, expected_ids):
    if not isinstance(predictions, list):
        raise ValueError("Предсказания должны быть списком")

    if len(predictions) != len(expected_ids):
        raise ValueError("Количество предсказаний не совпадает с количеством клиентов")

    customer_ids = set()
    for prediction in predictions:
        if not isinstance(prediction, dict):
            raise ValueError("Каждое предсказание должно быть словарем")

        customer_id = prediction.get("customer_id")
        if not isinstance(customer_id, str) or not customer_id:
            raise ValueError("customer_id должен быть непустой строкой")
        if customer_id in customer_ids:
            raise ValueError(f"Повторяющийся customer_id: {customer_id}")
        customer_ids.add(customer_id)

        score = prediction.get("score")
        if type(score) is not int and type(score) is not float:
            raise ValueError(f"score должен быть числом: {customer_id}")
        # В одной проверке типа и границ ругается Pylance
        if not (0 <= score <= 1 and math.isfinite(score)):
            raise ValueError(f"score должен быть конечным числом от 0 до 1: {customer_id}")

        label = prediction.get("label")
        if type(label) is not int or label not in (0, 1):
            raise ValueError(f"label должен быть целым 0 или 1: {customer_id}")
        
        if label != int(score >= 0.5):
            raise ValueError(f"label не соответствует score: {customer_id}")

    if customer_ids != set(expected_ids):
        raise ValueError("Количество и множество customer_id должны точно совпадать с expected_ids")


def replace_day(conn, day, model_version, predictions):
    if not predictions:
        raise ValueError("Empty predictions")

    DELETE_SQL = """
    DELETE FROM predictions
    WHERE business_date = %s AND model_version = %s
    """

    INSERT_SQL = """
    INSERT INTO predictions (
        business_date,
        model_version,
        customer_id,
        score,
        label)
    VALUES (%s, %s, %s, %s, %s)
    """

    rows = [
        (
            day,
            model_version,
            prediction["customer_id"],
            prediction["score"],
            prediction["label"],
        )
        for prediction in predictions
    ]

    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (day + ":" + model_version,))
            
            cur.execute(DELETE_SQL, (day, model_version))
            cur.executemany(INSERT_SQL, rows)
