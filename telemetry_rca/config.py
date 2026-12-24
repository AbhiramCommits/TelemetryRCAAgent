"""Settings, read from ``RCA_*`` environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict

WINDOW_S = 60
METRICS = ("cpu", "mem", "latency_p99", "error_rate", "throughput")
STATS = ("mean", "max", "std")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RCA_")

    kafka: str = "127.0.0.1:9092"
    cassandra_host: str = "127.0.0.1"
    cassandra_port: int = 9042
    # Any OpenAI-compatible chat endpoint; the key is optional for a local server.
    llm_url: str = "http://127.0.0.1:8123/v1"
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_api_key: str = ""


settings = Settings()
