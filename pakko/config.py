from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh"]
SearchContextSize = Literal["low", "medium", "high"]


class Settings(BaseSettings):
    telegram_bot_token: SecretStr = Field(alias="TELEGRAM_BOT_TOKEN")
    telegram_bot_username: str = Field(default="pakkkobot", alias="TELEGRAM_BOT_USERNAME")
    openai_api_key: SecretStr = Field(alias="OPENAI_API_KEY")

    openai_model: str = "gpt-6-luna"
    openai_reasoning_effort: ReasoningEffort = Field(
        default="medium",
        alias="OPENAI_REASONING_EFFORT",
    )
    openai_timeout_seconds: float = Field(default=30.0, gt=0)
    openai_request_retries: int = Field(default=2, ge=0, le=10)
    max_answer_seconds: float = Field(default=60.0, gt=0)
    telegram_delivery_reserve_seconds: float = Field(default=5.0, gt=0)
    telegram_delivery_retries: int = Field(default=2, ge=0, le=10)
    telegram_streaming_mode: Literal["off", "safe", "status"] = "status"
    telegram_rich_messages: bool = False
    telegram_draft_update_interval_ms: int = Field(default=800, ge=500, le=5000)
    default_ui_language: Literal["ru", "en"] = "ru"
    enable_private_topics: bool = False
    group_context_mode: Literal["personal", "shared"] = "personal"
    max_context_ttl_seconds: int = Field(default=86_400, ge=60, le=86_400)
    enable_voice_messages: bool = False
    transcription_model: Literal["gpt-transcribe"] = "gpt-transcribe"
    transcription_price_usd_per_minute: float = Field(default=0.0045, gt=0)
    transcription_timeout_seconds: float = Field(default=15, gt=0, le=60)
    max_voice_duration_seconds: int = Field(default=120, ge=1, le=600)
    max_voice_file_bytes: int = Field(default=4_000_000, ge=1, le=20_000_000)
    enable_media_groups: bool = True
    media_group_wait_ms: int = Field(default=750, ge=500, le=1000)
    enable_answer_actions: bool = True
    enable_feedback: bool = True
    answer_action_ttl_seconds: int = Field(default=1800, ge=60, le=86_400)
    max_llm_calls_per_request: int = Field(default=3, ge=1)
    max_input_tokens: int = Field(default=32_000, ge=6_000, le=272_000)
    max_total_input_tokens: int = Field(default=96_000, ge=6_000)
    max_output_tokens: int = Field(default=6_000, ge=16, le=128_000)
    max_total_output_tokens: int = Field(default=18_000, ge=16)
    max_tool_calls: int = Field(default=5, ge=1)
    max_tool_calls_per_attempt: int = Field(default=3, ge=1)
    enable_exact_tools: bool = True
    enable_structured_documents: bool = True
    document_retention_seconds: int = Field(default=0, ge=0, le=3600)
    enable_code_interpreter: bool = False
    code_container_price_usd: float = Field(default=0.03, ge=0.03, le=5)
    code_max_input_bytes: int = Field(default=2_000_000, ge=1024, le=4_000_000)
    max_local_tool_calls: int = Field(default=4, ge=1, le=12)
    enable_long_term_memory: bool = False
    max_memory_records_per_user: int = Field(default=200, ge=1, le=200)
    max_memory_record_chars: int = Field(default=1000, ge=32, le=1000)
    memory_retention_seconds: int = Field(default=180 * 86400, ge=60, le=365 * 86400)
    memory_retrieval_max_records: int = Field(default=10, ge=1, le=10)
    memory_context_token_budget: int = Field(default=1500, ge=128, le=1500)
    memory_extraction_max_cost_usd: float = Field(default=0.005, gt=0, le=0.05)
    memory_extraction_daily_cost_usd: float = Field(default=0.1, gt=0, le=10)
    enable_guest_mode: bool = False
    guest_request_timeout_seconds: float = Field(default=22, ge=3, le=45)
    guest_requests_per_user_per_day: int = Field(default=8, ge=1, le=100)
    guest_requests_per_day: int = Field(default=100, ge=1, le=10000)
    guest_max_cost_usd: float = Field(default=0.02, gt=0, le=0.10)
    enable_reminders: bool = False
    enable_scheduled_queries: bool = False
    enable_monitoring: bool = False
    max_scheduled_queries_per_user: int = Field(default=5, ge=1, le=5)
    max_monitors_per_user: int = Field(default=5, ge=1, le=5)
    scheduled_run_budget_usd: float | None = Field(default=None, gt=0, le=5)
    scheduled_daily_budget_usd: float | None = Field(default=None, gt=0, le=100)
    scheduled_min_interval_minutes: int = Field(default=60, ge=60, le=1440)
    monitor_max_days: int = Field(default=30, ge=1, le=366)
    max_active_reminders_per_user: int = Field(default=20, ge=1, le=20)
    max_active_reminders: int = Field(default=1000, ge=1, le=10000)
    scheduler_poll_interval_seconds: float = Field(default=5, ge=1, le=60)
    scheduler_max_concurrent_jobs: int = Field(default=2, ge=1, le=8)
    reminder_lateness_seconds: int = Field(default=3600, ge=60, le=86400)
    enable_product_metrics: bool = False
    product_metrics_retention_seconds: int = Field(default=30 * 86400, ge=86400, le=90 * 86400)
    enable_deep_research: bool = False
    enable_auto_research: bool = False
    research_timeout_seconds: float = Field(default=180, ge=30, le=300)
    research_budget_usd: float = Field(default=0.30, gt=0, le=5)
    research_max_topics: int = Field(default=3, ge=2, le=6)
    research_max_search_calls: int = Field(default=12, ge=2, le=20)
    research_parallelism: int = Field(default=3, ge=1, le=3)
    research_requests_per_user_per_day: int = Field(default=5, ge=1, le=50)
    search_tokens_per_call_reserve: int = Field(default=8192, ge=0)
    openai_input_price_usd_per_million: float = Field(default=0.10, gt=0)
    openai_cached_input_price_usd_per_million: float = Field(default=0.01, ge=0)
    openai_cache_write_price_usd_per_million: float = Field(default=0.125, ge=0)
    openai_output_price_usd_per_million: float = Field(default=0.50, gt=0)
    openai_web_search_price_usd_per_call: float = Field(default=0.01, gt=0)
    user_daily_budget_usd: float | None = Field(default=None, gt=0, le=1_000_000)
    global_daily_budget_usd: float | None = Field(default=None, gt=0, le=1_000_000)
    global_monthly_budget_usd: float | None = Field(default=None, gt=0, le=1_000_000)

    database_path: Path = Field(default=Path("data/pakko.sqlite3"), alias="DATABASE_PATH")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    enable_web_search: bool = Field(default=True, alias="ENABLE_WEB_SEARCH")
    search_strategy: Literal["adaptive", "adaptive_v3", "always"] = "adaptive"
    reasoning_strategy: Literal["adaptive", "adaptive_v3", "fixed"] = "adaptive"
    max_reasoning_effort: ReasoningEffort = "high"
    prompt_version: Literal["v1", "v2", "v3"] = "v2"
    citation_strategy: Literal["legacy", "structured"] = "structured"
    answer_verification: Literal["off", "selective", "selective_v3", "always"] = "selective"
    max_answer_revisions: int = Field(default=1, ge=0, le=2)
    verification_min_seconds: float = Field(default=8, gt=0)
    context_strategy: Literal["legacy", "budgeted", "relevant"] = "budgeted"
    image_detail: Literal["low", "adaptive"] = "low"
    context_token_budget: int | None = Field(default=None, ge=6_000, le=272_000)
    summary_token_threshold: int | None = Field(default=12_000, ge=256)
    web_search_context_size: SearchContextSize = Field(
        default="medium",
        alias="WEB_SEARCH_CONTEXT_SIZE",
    )

    context_ttl_seconds: int = Field(default=600, ge=60, alias="CONTEXT_TTL_SECONDS")
    max_recent_messages: int = Field(default=12, ge=2, alias="MAX_RECENT_MESSAGES")
    summarize_after_messages: int = Field(default=24, ge=4, alias="SUMMARIZE_AFTER_MESSAGES")
    max_input_file_bytes: int = Field(
        default=20_000_000,
        ge=1,
        le=20_000_000,
        alias="MAX_INPUT_FILE_BYTES",
    )
    max_attachment_bytes: int = Field(default=20_000_000, ge=1, le=20_000_000)
    max_attachments: int = Field(default=1, ge=1, le=4)
    max_user_message_chars: int = Field(default=4096, ge=1, le=4096)
    max_concurrent_requests: int = Field(default=10, ge=1)
    max_concurrent_requests_per_user: int = Field(default=1, ge=1)
    max_pending_requests: int = Field(default=20, ge=0)
    max_pending_requests_per_user: int = Field(default=2, ge=1)
    max_queue_wait_seconds: float = Field(default=10, gt=0)
    user_requests_per_minute: int = Field(default=5, ge=1)
    user_requests_per_day: int = Field(default=100, ge=1)
    chat_requests_per_minute: int = Field(default=20, ge=1)
    access_mode: Literal["public", "users", "chats"] = "public"
    allowed_user_ids: frozenset[int] = frozenset()
    allowed_chat_ids: frozenset[int] = frozenset()
    blocked_user_ids: frozenset[int] = frozenset()
    sqlite_busy_timeout_seconds: float = Field(default=2, gt=0, le=30)
    summary_timeout_seconds: float = Field(default=30, gt=0)
    summary_queue_size: int = Field(default=20, ge=1)
    summary_max_output_tokens: int = Field(default=1200, ge=16)
    cleanup_interval_seconds: float = Field(default=60, gt=0)
    message_retention_seconds: int = Field(default=86_400, ge=60)
    summary_retention_seconds: int = Field(default=86_400, ge=60)
    dedup_retention_seconds: int = Field(default=86_400, ge=60)
    technical_retention_seconds: int = Field(default=172_800, ge=86_400)
    financial_retention_seconds: int = Field(default=3_456_000, ge=2_764_800)
    shutdown_timeout_seconds: float = Field(default=10, gt=0)
    healthcheck_path: Path | None = None
    healthcheck_max_age_seconds: int = Field(default=45, ge=15)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )

    @field_validator("telegram_bot_token", "openai_api_key")
    @classmethod
    def require_secret(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("Required credential is empty")
        return value

    @field_validator("telegram_bot_token")
    @classmethod
    def validate_telegram_token(cls, value: SecretStr) -> SecretStr:
        identity, separator, token = value.get_secret_value().partition(":")
        if not separator or not identity.isascii() or not identity.isdigit() or not token.isascii():
            raise ValueError("Invalid Telegram bot token format")
        if any(char.isspace() for char in token):
            raise ValueError("Invalid Telegram bot token format")
        return value

    @model_validator(mode="after")
    def validate_limits(self) -> "Settings":
        if (
            self.context_token_budget is not None
            and self.context_token_budget > self.max_input_tokens
        ):
            raise ValueError("CONTEXT_TOKEN_BUDGET must not exceed MAX_INPUT_TOKENS")
        if not self.openai_model.strip():
            raise ValueError("OPENAI_MODEL must not be empty")
        if self.max_recent_messages >= self.summarize_after_messages:
            raise ValueError("MAX_RECENT_MESSAGES must be below SUMMARIZE_AFTER_MESSAGES")
        if self.max_concurrent_requests_per_user > self.max_concurrent_requests:
            raise ValueError("Per-user concurrency exceeds global concurrency")
        if self.max_output_tokens > self.max_total_output_tokens:
            raise ValueError("MAX_OUTPUT_TOKENS exceeds MAX_TOTAL_OUTPUT_TOKENS")
        if self.max_input_tokens > self.max_total_input_tokens:
            raise ValueError("MAX_INPUT_TOKENS exceeds MAX_TOTAL_INPUT_TOKENS")
        if self.openai_cached_input_price_usd_per_million > self.openai_input_price_usd_per_million:
            raise ValueError("Cached input price exceeds the uncached input price")
        if self.access_mode == "users" and not self.allowed_user_ids:
            raise ValueError("ACCESS_MODE=users requires ALLOWED_USER_IDS")
        if self.access_mode == "chats" and not self.allowed_chat_ids:
            raise ValueError("ACCESS_MODE=chats requires ALLOWED_CHAT_IDS")
        if self.openai_model != "gpt-6-luna" and any(
            (
                self.user_daily_budget_usd,
                self.global_daily_budget_usd,
                self.global_monthly_budget_usd,
            )
        ):
            required_prices = {
                "openai_input_price_usd_per_million",
                "openai_output_price_usd_per_million",
                "openai_cached_input_price_usd_per_million",
                "openai_cache_write_price_usd_per_million",
            }
            if required_prices - self.model_fields_set:
                raise ValueError("Set all model token prices explicitly for a custom model budget")
        return self

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Unsupported log level")
        return level

    @field_validator("telegram_bot_username")
    @classmethod
    def normalize_username(cls, value: str) -> str:
        username = value.strip()
        if username.startswith("@"):
            username = username[1:]
        if not username:
            raise ValueError("Telegram bot username must not be empty")
        return username


@lru_cache
def load_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # Required values come from the environment.
