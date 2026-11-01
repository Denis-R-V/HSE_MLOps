from __future__ import annotations

from typing import Any

import pendulum
import requests
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.sdk import BaseHook, Param, dag, task

import batch_common

TZ = "Europe/Moscow"


@dag(
    dag_id="hw_basic_batch_inference",
    start_date=pendulum.datetime(2026, 9, 1, tz=TZ),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "business_date": Param("2026-09-01", type="string", format="date"),
        "batch_size": Param(32, type="integer", minimum=1, maximum=1000),
    },
    default_args={
        "retries": 2,
        "retry_delay": pendulum.duration(seconds=5),
        "execution_timeout": pendulum.duration(minutes=2),
    },
    tags=["homework", "basic"],
)
def hw_basic_batch_inference():
    @task(multiple_outputs=False)
    def extract(**context: Any) -> dict:
        explicit = context["params"]["business_date"]
        interval_start = context.get("data_interval_start")
        day = batch_common.business_date(explicit, interval_start)
        
        conn = BaseHook.get_connection("source_api")
        host = conn.host
        
        data_response = requests.get(f"{host}/basic/{day}.json", timeout=10)
        data_response.raise_for_status()
        payload = data_response.json()
        if payload.get("business_date") != day:
            raise ValueError("Источник вернул другой день")
        
        model_response = requests.get(f"{host}/models/v1.json", timeout=10)
        model_response.raise_for_status()
        
        print(f"{day}: получено {len(payload["rows"])} строк")

        return batch_common.save({
            "business_date": day,
            "rows": payload["rows"],
            "model": model_response.json(),
            "model_sha256": batch_common.digest(model_response.content)
        })

    @task(retries=0, multiple_outputs=False)
    def infer(ref: dict, **context: Any) -> dict:
        payload = batch_common.read(ref)
    
        rows = batch_common.validate_rows(payload["rows"], payload["business_date"])
        predictions = batch_common.infer_batches(rows, payload["model"], context["params"]["batch_size"])
        batch_common.validate_predictions(predictions, [row["customer_id"] for row in rows])       
        
        model_version = "v1" # хардкод, так как в описании указано v1

        return batch_common.save({
            "business_date": payload["business_date"],
            "model_version": model_version,    
            "predictions": predictions,
            "model_sha256": payload["model_sha256"]
        })

    @task(multiple_outputs=False)
    def publish(ref: dict, **context: Any) -> dict:
        payload = batch_common.read(ref)

        hook = PostgresHook(postgres_conn_id="warehouse")
        conn = hook.get_conn()
        try:
            batch_common.replace_day(conn, payload["business_date"], payload["model_version"], payload["predictions"])
        finally:
            conn.close()
            
        return {
            "business_date": payload["business_date"],
            "model_version": payload["model_version"],
            "rows": len(payload["predictions"])
            }
    
    publish(infer(extract()))


hw_basic_batch_inference()
