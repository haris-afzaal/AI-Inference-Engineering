import os
from pydantic import BaseModel, Field, ValidationError


class ServiceSettings(BaseModel):
    app_name: str = Field(default="track1-inference-service", min_length=1)
    model_id: str = Field(default="fake-llm-v1", min_length=1)
    max_prompt_chars: int = Field(default=4096, ge=1, le=32768)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    startup_delay_sec: float = Field(default=0.0, ge=0.0, le=30.0)
    force_unready: bool = Field(default=False)
    max_concurrent_requests: int = Field(default=2, ge=1, le=128)
    max_queue_size: int = Field(default=2, ge=0, le=512)
    default_deadline_sec: float = Field(default=2.0, gt=0.0, le=60.0)
    drain_timeout_sec: float = Field(default=5.0, ge=0.0, le=120.0)
    drain_log_path: str = Field(default="logs/day53-drain.jsonl", min_length=1)

    @classmethod
    def from_env(cls) -> "ServiceSettings":
        raw = {
            "app_name": os.getenv("INFERENCE_APP_NAME", "track1-inference-service"),
            "model_id": os.getenv("INFERENCE_MODEL_ID", "fake-llm-v1"),
            "max_prompt_chars": int(os.getenv("INFERENCE_MAX_PROMPT_CHARS", "4096")),
            "max_new_tokens": int(os.getenv("INFERENCE_MAX_NEW_TOKENS", "256")),
            "startup_delay_sec": float(os.getenv("INFERENCE_STARTUP_DELAY_SEC", "0.0")),
            "force_unready": os.getenv("INFERENCE_FORCE_UNREADY", "false").lower() in ("1", "true", "yes"),
            "max_concurrent_requests": int(os.getenv("INFERENCE_MAX_CONCURRENT", "2")),
            "max_queue_size": int(os.getenv("INFERENCE_MAX_QUEUE_SIZE", "2")),
            "default_deadline_sec": float(os.getenv("INFERENCE_DEFAULT_DEADLINE_SEC", "2.0")),
            "drain_timeout_sec": float(os.getenv("INFERENCE_DRAIN_TIMEOUT_SEC", "5.0")),
            "drain_log_path": os.getenv("INFERENCE_DRAIN_LOG_PATH", "logs/day53-drain.jsonl"),
        }
        return cls(**raw)


def validate_settings_or_raise() -> ServiceSettings:
    try:
        return ServiceSettings.from_env()
    except (ValueError, ValidationError) as exc:
        raise RuntimeError(f"Invalid service configuration: {exc}") from exc
