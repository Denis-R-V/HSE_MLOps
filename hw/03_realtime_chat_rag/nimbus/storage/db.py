import os

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv()


def get_connection():
    return psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "nimbusdesk"),
        user=os.getenv("POSTGRES_USER", "nimbus"),
        password=os.environ["POSTGRES_PASSWORD"],
        row_factory=dict_row,
    )