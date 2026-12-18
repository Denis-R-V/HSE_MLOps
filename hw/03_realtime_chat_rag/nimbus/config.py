import os
import tomllib
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
with (ROOT / "pyproject.toml").open("rb") as f:
    settings = tomllib.load(f)["tool"]["nimbus"]

AGENT = settings["agent"]
RETRIEVAL = settings["retrieval"]


def domain_url() -> str:
    # Tests start an isolated HTTP server on an ephemeral port.
    return os.getenv("DOMAIN_URL", AGENT["domain_url"])


def model_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=AGENT["base_url"],
        api_key="EMPTY",
        http_client=DefaultAsyncHttpxClient(trust_env=False),
        max_retries=0,
        timeout=AGENT["model_timeout"],
    )
