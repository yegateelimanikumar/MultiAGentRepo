"""Central configuration (env vars / .env). Shared by API, worker and agents."""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="TRP_", extra="ignore")

    # --- LLM ---------------------------------------------------------------
    llm_provider: Literal["heuristic", "gemini", "ollama"] = "heuristic"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    ollama_num_ctx: int = 8192  # Ollama defaults to 2048, which truncates rubric + evidence prompts
    ollama_keep_alive: str = "10m"  # keep the model loaded between attribute jobs
    ollama_structured_output: bool = True  # send a JSON schema as `format` (Ollama >= 0.5)
    llm_timeout_seconds: float = 60.0

    # --- Messaging ---------------------------------------------------------
    broker: Literal["memory", "rabbitmq", "servicebus"] = "memory"
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    servicebus_connection_string: str | None = None
    work_queue: str = "assessment-attribute-jobs"
    results_queue: str = "assessment-attribute-results"
    worker_concurrency: int = 4
    # When broker=memory the API process runs the worker in-process.
    embedded_worker: bool = True

    # --- Persistence -------------------------------------------------------
    database_path: str = "data/assessments.db"
    checkpoint_path: str = "data/checkpoints.db"

    # --- Agent behaviour ---------------------------------------------------
    confidence_threshold: float = 0.70  # below this -> human review
    human_review_enabled: bool = True
    tech_research_offline: bool = False  # True = only the bundled catalog, no HTTP
    trusted_sources: list[str] = ["https://endoflife.date/api"]
    sync_max_attributes: int = 3  # sync endpoint refuses bigger payloads

    # --- Security ----------------------------------------------------------
    api_key: str | None = None  # if set, callers must send X-API-Key


@lru_cache
def get_settings() -> Settings:
    return Settings()
